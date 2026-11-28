# %% [markdown]
# # Rista NNUE Training on Google Colab (T4 GPU + jw1912/bullet)
#
# - **Architecture**: `(768 -> 256)x2 -> 1` with SCReLU (`QA = 255`, `QB = 64`)
# - **Quantization**: `l0w`/`l0b` (`i16`, scale `255`), `l1w` (`i16`, scale `64`), `l1b` (`i16`, scale `255 * 64`)
# - **Safety**: `l1w` clamped to `[-1.98, 1.98]` via `AdamWParams` to prevent `int16_t` AVX2 overflow
# - **Dataset**: Standard Chess ONLY from `linrock/bullet-training-data` (`S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-*.bullet.bin.zst`)
# - **Persistence**: Auto-backup checkpoints to Google Drive & auto-resume on Colab disconnect

# %%
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# ==============================================================================
# CONFIGURATION
# ==============================================================================
NET_ID = "rista_768_256x2"
HL_SIZE = 256

# Dataset: Standard Chess ONLY (Lc0 T77nov & T79 mar-apr-may, deduplicated, filtered)
# Each bullet ChessBoard record is exactly 32 bytes.
# 50_000_000 positions = 1.6 GB | 100_000_000 positions = 3.2 GB
TARGET_POSITIONS = 100_000_000
DATASET_URLS = [
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst",
    # Add iter-2 if you want to split positions across 2 shards:
    # "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-2.bullet.bin.zst",
]

# Training schedule
BATCH_SIZE = 16_384
BATCHES_PER_SUPERBATCH = 6104  # ~100M positions per superbatch
END_SUPERBATCH = 40            # 40 superbatches = ~4B positions (~1.7 - 2.5h on Colab T4)
SAVE_RATE = 5                  # Save checkpoint + sync to Drive every 5 superbatches
INITIAL_LR = 0.001
WDL_PROPORTION = 0.75
EVAL_SCALE = 400.0
CPU_THREADS = 2                # Colab Free T4 has 2 vCPUs

# Paths
WORK_DIR = Path("/content/bullet_train")
DATA_DIR = Path("/content/data")
BULLET_DIR = WORK_DIR / "bullet"
TRAINER_DIR = WORK_DIR / "train_rista"
CKPT_DIR = WORK_DIR / "checkpoints"
DRIVE_MOUNT = Path("/content/drive")
DRIVE_BACKUP_DIR = DRIVE_MOUNT / "MyDrive" / "Rista_NNUE_Checkpoints"


def run(cmd: str, env: dict | None = None, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
    # Use a pseudo-terminal on Linux/Colab so Rust/Cargo/bullet flush live \r progress unbuffered.
    if os.name == "posix":
        import pty
        import select

        master_fd, slave_fd = pty.openpty()
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            stdin=subprocess.DEVNULL,
            stdout=slave_fd,
            stderr=slave_fd,
            env=env,
            close_fds=True,
        )
        os.close(slave_fd)
        try:
            while True:
                rlist, _, _ = select.select([master_fd], [], [], 0.2)
                if master_fd in rlist:
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
                elif proc.poll() is not None:
                    break
        finally:
            os.close(master_fd)
        rc = proc.wait()
    else:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()

    if check and rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {cmd}")
    return rc


def mount_drive() -> bool:
    if DRIVE_BACKUP_DIR.parent.parent.exists():
        DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[Drive] Already mounted. Backup dir: {DRIVE_BACKUP_DIR}")
        return True
    try:
        from google.colab import drive  # type: ignore

        print("[Drive] Mounting Google Drive...")
        drive.mount(str(DRIVE_MOUNT))
        DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        print(f"[Drive] Mounted. Backup dir: {DRIVE_BACKUP_DIR}")
        return True
    except Exception as exc:
        print(f"[Drive] Not mounted ({exc}). Running without Google Drive backup.")
        return False


def setup_cuda_env() -> dict:
    env = os.environ.copy()
    run("nvidia-smi", env=env)

    cuda_path = env.get("CUDA_PATH", "")
    if not cuda_path or not Path(cuda_path).exists():
        candidates = [Path("/usr/local/cuda")] + sorted(Path("/usr/local").glob("cuda-*"), reverse=True)
        for cand in candidates:
            if cand.exists() and (cand / "include").exists():
                cuda_path = str(cand)
                break
    if not cuda_path or not Path(cuda_path).exists():
        raise RuntimeError("Could not locate CUDA installation (CUDA_PATH). Make sure Colab GPU runtime is enabled.")

    env["CUDA_PATH"] = cuda_path
    ld_paths = [f"{cuda_path}/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu"]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths + ([existing_ld] if existing_ld else []))
    print(f"[CUDA] CUDA_PATH={env['CUDA_PATH']}")
    return env


def install_deps(env: dict) -> dict:
    # zstd for streaming dataset decompression
    if shutil.which("zstd") is None:
        print("[Deps] Installing zstd...")
        run("apt-get update -qq && apt-get install -y -qq zstd curl", env=env)

    # Rust >= 1.87 (bullet uses edition = "2024")
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"

    need_rust = shutil.which("cargo", path=env["PATH"]) is None
    if not need_rust:
        out = subprocess.check_output(["rustc", "--version"], env=env, text=True).strip()
        print(f"[Rust] Found {out}")
        m = re.search(r"rustc (\d+)\.(\d+)", out)
        if m and (int(m.group(1)), int(m.group(2))) < (1, 87):
            print("[Rust] Version < 1.87, updating via rustup...")
            run("rustup update stable && rustup default stable", env=env)
    else:
        print("[Rust] Installing rustup (stable)...")
        run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable", env=env)
        run("rustc --version && cargo --version", env=env)

    return env


def setup_bullet_trainer(env: dict) -> Path:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if not BULLET_DIR.exists():
        print("[Bullet] Cloning jw1912/bullet...")
        run(f"git clone --depth 1 https://github.com/jw1912/bullet.git '{BULLET_DIR}'", env=env)
    else:
        print("[Bullet] Using existing repo at", BULLET_DIR)

    (TRAINER_DIR / "src").mkdir(parents=True, exist_ok=True)

    cargo_toml = f"""[package]
name = "train_rista"
version = "0.1.0"
edition = "2024"

[dependencies]
bullet_lib = {{ path = "{BULLET_DIR}/crates/bullet_lib", features = ["cuda"] }}
"""
    (TRAINER_DIR / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")

    main_rs = f"""use bullet_lib::{{
    game::inputs::Chess768,
    nn::optimiser::{{AdamW, AdamWParams}},
    trainer::{{
        save::SavedFormat,
        schedule::{{TrainingSchedule, TrainingSteps, lr, wdl}},
        settings::LocalSettings,
    }},
    value::{{ValueTrainerBuilder, loader::DirectSequentialDataLoader}},
}};

fn main() {{
    let hl_size = {HL_SIZE};
    let dataset_path = std::env::var("DATASET_PATH").expect("DATASET_PATH env var must be set");
    let output_dir = std::env::var("OUTPUT_DIR").expect("OUTPUT_DIR env var must be set");
    let start_superbatch: usize = std::env::var("START_SUPERBATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let end_superbatch: usize = {END_SUPERBATCH};

    if start_superbatch > end_superbatch {{
        println!("Training already completed (start_superbatch={{start_superbatch}} > end_superbatch={{end_superbatch}}).");
        return;
    }}

    let initial_lr = {INITIAL_LR}f32;
    let final_lr = {INITIAL_LR}f32 * 0.3f32.powi(5);
    let wdl_proportion = {WDL_PROPORTION}f32;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").round().quantise::<i16>(64),
            SavedFormat::id("l1b").round().quantise::<i16>(255 * 64),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {{
            let l0 = builder.new_affine("l0", 768, hl_size);
            let l1 = builder.new_affine("l1", 2 * hl_size, 1);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer)
        }});

    // Clamp l1w to [-1.98, 1.98] to prevent int16_t overflow in AVX2 (x * w) * x with QA=255
    let clamped_params = AdamWParams {{
        min_weight: -1.98,
        max_weight: 1.98,
        ..Default::default()
    }};
    trainer.optimiser.set_params_for_weight("l1w", clamped_params);

    if let Ok(ckpt_path) = std::env::var("RESUME_CHECKPOINT") {{
        if !ckpt_path.is_empty() {{
            println!("Resuming optimiser & weights from checkpoint: {{ckpt_path}}");
            trainer
                .optimiser
                .load_from_checkpoint(&ckpt_path)
                .expect("Failed to load checkpoint");
        }}
    }}

    let schedule = TrainingSchedule {{
        net_id: "{NET_ID}".to_string(),
        eval_scale: {EVAL_SCALE}f32,
        steps: TrainingSteps {{
            batch_size: {BATCH_SIZE},
            batches_per_superbatch: {BATCHES_PER_SUPERBATCH},
            start_superbatch,
            end_superbatch,
        }},
        wdl_scheduler: wdl::ConstantWDL {{ value: wdl_proportion }},
        lr_scheduler: lr::CosineDecayLR {{
            initial_lr,
            final_lr,
            final_superbatch: end_superbatch,
        }},
        save_rate: {SAVE_RATE},
    }};

    let settings = LocalSettings {{
        threads: {CPU_THREADS},
        test_set: None,
        output_directory: Box::leak(output_dir.into_boxed_str()),
        batch_queue_size: 32,
    }};

    let dataloader = DirectSequentialDataLoader::new(&[dataset_path.as_str()]);
    trainer.run(&schedule, &settings, &dataloader);
}}
"""
    (TRAINER_DIR / "src" / "main.rs").write_text(main_rs, encoding="utf-8")

    print("[Build] Compiling train_rista (--release, CUDA)...")
    run(f"cd '{TRAINER_DIR}' && cargo build --release", env=env)
    binary = TRAINER_DIR / "target" / "release" / "train_rista"
    if not binary.exists():
        raise RuntimeError(f"Expected binary not found at {binary}")
    print(f"[Build] Ready: {binary}")
    return binary


def download_dataset(env: dict) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / "train.data"
    record_size = 32
    positions_per_shard = TARGET_POSITIONS // len(DATASET_URLS)
    target_bytes_total = positions_per_shard * len(DATASET_URLS) * record_size

    if out_file.exists() and out_file.stat().st_size == target_bytes_total:
        print(f"[Data] Reusing existing dataset ({out_file.stat().st_size / 1e9:.2f} GB): {out_file}")
        return out_file

    tmp_file = DATA_DIR / "train.data.tmp"
    if tmp_file.exists():
        tmp_file.unlink()

    bytes_per_shard = positions_per_shard * record_size
    print(
        f"[Data] Streaming {TARGET_POSITIONS:,} Standard Chess positions "
        f"({target_bytes_total / 1e9:.2f} GB) across {len(DATASET_URLS)} shard(s)..."
    )

    max_retries = 3
    for idx, url in enumerate(DATASET_URLS, start=1):
        part_file = DATA_DIR / f"shard_{idx}.data"
        print(f"[Data] Shard {idx}/{len(DATASET_URLS)}: {url}")

        for attempt in range(1, max_retries + 1):
            if part_file.exists():
                part_file.unlink()

            # Do not use `set -o pipefail`: when `head -c` closes the pipe after
            # reading `bytes_per_shard`, `zstd` (exit 1/70) and `curl` (exit 23)
            # exit non-zero on EPIPE. Exact byte count verifies stream integrity.
            cmd = f"curl -fSL '{url}' | zstd -dc | head -c {bytes_per_shard} > '{part_file}'"
            proc = subprocess.Popen(
                ["bash", "-lc", cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )

            last_report = time.time()
            while proc.poll() is None:
                time.sleep(2.0)
                if time.time() - last_report >= 5.0 and part_file.exists():
                    written = part_file.stat().st_size
                    pct = (written / bytes_per_shard) * 100.0
                    print(
                        f"  [Data] Shard {idx} progress: {written / 1e9:.2f} / {bytes_per_shard / 1e9:.2f} GB ({pct:.1f}%)",
                        flush=True,
                    )
                    last_report = time.time()

            _, stderr_out = proc.communicate()
            actual = part_file.stat().st_size if part_file.exists() else 0
            if actual == bytes_per_shard:
                break

            print(
                f"  [Data] Attempt {attempt}/{max_retries} incomplete "
                f"(got {actual:,} / {bytes_per_shard:,} bytes). "
                f"stderr: {(stderr_out or '').strip()[:300]}",
                flush=True,
            )
            if attempt == max_retries:
                raise RuntimeError(
                    f"Shard {idx} failed after {max_retries} attempts: got {actual} bytes, expected {bytes_per_shard}"
                )
            time.sleep(3.0)

        with open(tmp_file, "ab") as dst, open(part_file, "rb") as src:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        part_file.unlink()

    tmp_file.rename(out_file)
    print(f"[Data] Dataset ready: {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
    return out_file


REQUIRED_CKPT_FILES = ("weights.bin", "momentum.bin", "velocity.bin", "quantised.bin", "log.txt")


def is_complete_checkpoint(ckpt_dir: Path) -> bool:
    return all((ckpt_dir / fname).is_file() and (ckpt_dir / fname).stat().st_size > 0 for fname in REQUIRED_CKPT_FILES)


def find_latest_checkpoint(search_dir: Path) -> tuple[int, Path] | None:
    if not search_dir.exists():
        return None
    pattern = re.compile(rf"^{re.escape(NET_ID)}-(\d+)$")
    best: tuple[int, Path] | None = None
    for entry in search_dir.iterdir():
        if not entry.is_dir():
            continue
        m = pattern.match(entry.name)
        if not m:
            continue
        if is_complete_checkpoint(entry):
            sb = int(m.group(1))
            if best is None or sb > best[0]:
                best = (sb, entry)
    return best


def sync_checkpoints_to_drive(drive_enabled: bool) -> None:
    if not drive_enabled or not CKPT_DIR.exists():
        return
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for entry in CKPT_DIR.iterdir():
        if not entry.is_dir():
            continue
        if not is_complete_checkpoint(entry):
            continue
        dst = DRIVE_BACKUP_DIR / entry.name
        if dst.exists() and is_complete_checkpoint(dst):
            continue
        tmp_dst = DRIVE_BACKUP_DIR / f".{entry.name}.tmp"
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst, ignore_errors=True)
        shutil.copytree(entry, tmp_dst)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        tmp_dst.rename(dst)
        print(f"\n[Backup] Synced checkpoint '{entry.name}' to Google Drive.", flush=True)


def main() -> None:
    drive_enabled = mount_drive()
    env = setup_cuda_env()
    env = install_deps(env)
    binary = setup_bullet_trainer(env)
    dataset_path = download_dataset(env)

    # Check Drive or local checkpoints for auto-resume
    start_superbatch = 1
    resume_ckpt = ""

    local_latest = find_latest_checkpoint(CKPT_DIR)
    drive_latest = find_latest_checkpoint(DRIVE_BACKUP_DIR) if drive_enabled else None

    chosen = None
    if local_latest and drive_latest:
        chosen = local_latest if local_latest[0] >= drive_latest[0] else drive_latest
    else:
        chosen = local_latest or drive_latest

    if chosen is not None:
        sb, ckpt_path = chosen
        if ckpt_path.parent != CKPT_DIR:
            local_copy = CKPT_DIR / ckpt_path.name
            if not local_copy.exists():
                print(f"[Resume] Restoring '{ckpt_path.name}' from Drive to local SSD...")
                shutil.copytree(ckpt_path, local_copy)
            ckpt_path = local_copy
        start_superbatch = sb + 1
        resume_ckpt = str(ckpt_path)
        print(f"[Resume] Found checkpoint at superbatch {sb}. Next superbatch: {start_superbatch}")

    train_env = env.copy()
    train_env["DATASET_PATH"] = str(dataset_path)
    train_env["OUTPUT_DIR"] = str(CKPT_DIR)
    train_env["START_SUPERBATCH"] = str(start_superbatch)
    train_env["RESUME_CHECKPOINT"] = resume_ckpt

    stop_sync = threading.Event()

    def backup_loop() -> None:
        while not stop_sync.wait(30.0):
            try:
                sync_checkpoints_to_drive(drive_enabled)
            except Exception as exc:
                print(f"\n[Backup] Warning: {exc}", flush=True)

    sync_thread = threading.Thread(target=backup_loop, daemon=True)
    sync_thread.start()

    t0 = time.time()
    try:
        print(f"\n[Train] Starting {NET_ID} (superbatches {start_superbatch}..={END_SUPERBATCH})...")
        run(f"'{binary}'", env=train_env)
    finally:
        stop_sync.set()
        sync_thread.join(timeout=5.0)
        sync_checkpoints_to_drive(drive_enabled)

    elapsed = time.time() - t0
    print(f"\n[Done] Training finished in {elapsed / 60:.1f} minutes.")
    final_ckpt = CKPT_DIR / f"{NET_ID}-{END_SUPERBATCH}"
    if final_ckpt.exists():
        print(f"[Done] Final checkpoint: {final_ckpt}")
        if drive_enabled:
            print(f"[Done] Google Drive backup: {DRIVE_BACKUP_DIR / final_ckpt.name}")


if __name__ == "__main__":
    main()
