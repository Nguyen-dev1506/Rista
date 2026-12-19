# %% [markdown]
# # Rista NNUE v5 Training on Google Colab (T4 / L4 / A100 GPU + jw1912/bullet)
#
# - **Architecture**: `(768 * 8 -> 768)x2 -> 8` with SCReLU (`QA = 255`, `QB = 64`, `EVAL_SCALE = 400`)
# - **Input Buckets**: `ChessBucketsMirrored` (`K = 8` horizontally mirrored king buckets) + `l0f` factoriser (`768 -> 768`) merged into `l0w` on export
# - **Output Buckets**: `MaterialCount<8>` (8 material-phase output heads)
# - **Quantization & Export (`rista_768_k8_b8.nnue`)**:
#   - `l0w`: `i16[(768 * 8) * 768]` (scale `255`, `l0w + l0f` merged, 9,437,184 bytes)
#   - `l0b`: `i16[768]` (scale `255`, 1,536 bytes)
#   - `l1w`: `i16[8 * 1536]` (scale `64`, transposed to `[bucket][2 * 768]`, 24,576 bytes)
#   - `l1b`: `i16[8]` (scale `255 * 64`, 16 bytes)
#   - Total raw binary size: `9,463,312` bytes (verifier also accepts Bullet's 48-byte `"bullet" * 8` tail padding = `9,463,360` bytes and strips it cleanly on `.nnue` export)
# - **Safety**: `l0w` & `l0f` clamped to `[-0.99, 0.99]` (merged `[-1.98, 1.98]`) and `l1w` clamped to `[-1.98, 1.98]` via `AdamWParams` to prevent `int16_t` AVX2 overflow
# - **Dataset & Validation**: 8 shards (`1B` positions) from `linrock/bullet-training-data` S2 (`iter-1..8`) + separate `5M`-position validation set (`iter-12`) to track overfitting
# - **Schedule**: `200` superbatches, `CosineDecayLR` (`1e-3 -> 1e-5`), `LinearWDL` (`0.50 -> 0.85`), `save_rate = 10`
# - **Persistence**: Auto-backup checkpoints, periodic `.nnue` exports (`sb010..sb200`), and final `rista_768_k8_b8.nnue` to Google Drive & auto-resume
#
# ## Quick Google Colab Cell Usage
# ```python
# # Cell 1: Mount Drive & Clone repo
# from google.colab import drive
# drive.mount('/content/drive')
# !git clone https://github.com/<your-user>/Rista_beta_3.7.git /content/Rista
# %cd /content/Rista
#
# # Cell 2 (optional): Fast smoke test (~2-3 min)
# !python tools/colab_bullet_train_v5.py --smoke
#
# # Cell 3: Full training (~1B positions + 5M val, 200 superbatches)
# !python tools/colab_bullet_train_v5.py
# ```

# %%
from __future__ import annotations

import argparse
import array
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# ==============================================================================
# ARCHITECTURE & QUANTIZATION CONSTANTS
# ==============================================================================
NET_ID = "rista_768_k8_b8"
INPUT_SIZE = 768
NUM_INPUT_BUCKETS = 8
FEATURE_SIZE = INPUT_SIZE * NUM_INPUT_BUCKETS  # 768 * 8 = 6,144
HL_SIZE = 768
NUM_OUTPUT_BUCKETS = 8
QA = 255
QB = 64
EVAL_SCALE = 400.0

# 32 half-board squares (files A-D, ranks 1-8) -> 8 mirrored king input buckets (0..7)
BUCKET_LAYOUT: tuple[int, ...] = (
    0, 1, 2, 3,  # rank 1 (a1/h1, b1/g1, c1/f1, d1/e1)
    4, 4, 5, 5,  # rank 2
    6, 6, 6, 6,  # rank 3
    6, 6, 6, 6,  # rank 4
    7, 7, 7, 7,  # rank 5
    7, 7, 7, 7,  # rank 6
    7, 7, 7, 7,  # rank 7
    7, 7, 7, 7,  # rank 8
)

assert len(BUCKET_LAYOUT) == 32
assert len(set(BUCKET_LAYOUT)) == NUM_INPUT_BUCKETS

L0W_BYTES = FEATURE_SIZE * HL_SIZE * 2              # 6144 * 768 * sizeof(i16) = 9,437,184
L0B_BYTES = HL_SIZE * 2                           # 768 * sizeof(i16)        =     1,536
L1W_BYTES = NUM_OUTPUT_BUCKETS * (2 * HL_SIZE) * 2  # 8 * 1536 * sizeof(i16)   =    24,576
L1B_BYTES = NUM_OUTPUT_BUCKETS * 2                # 8 * sizeof(i16)          =        16
RAW_NET_BYTES = L0W_BYTES + L0B_BYTES + L1W_BYTES + L1B_BYTES  # 9,463,312 bytes
BULLET_TAIL_MAGIC = b"bullet" * 8                   # 48-byte alignment padding written by bullet_lib
BULLET_TAIL_BYTES = len(BULLET_TAIL_MAGIC)          # 48 bytes

# ==============================================================================
# DEFAULT DATASET & SCHEDULE (T4 / L4 / A100)
# ==============================================================================
# Standard Chess ONLY (Lc0 T77nov & T79 mar-apr-may, deduplicated, filtered).
# Each bullet ChessBoard record is exactly 32 bytes.
# 1_000_000_000 positions = 32.0 GB across 8 shards (125M each).
# Separate validation shard (iter-12): 5_000_000 positions = 160 MB.
DEFAULT_POSITIONS = 1_000_000_000
DEFAULT_TARGET_POSITIONS = DEFAULT_POSITIONS
DEFAULT_DATASET_URLS = [
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-1.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-2.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-3.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-4.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-5.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-6.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-7.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-8.bullet.bin.zst",
]
DEFAULT_VAL_POSITIONS = 5_000_000
DEFAULT_VAL_URL = (
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/"
    "test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-12.bullet.bin.zst"
)
DEFAULT_VAL_FREQ = 256

DEFAULT_BATCH_SIZE = 16_384
DEFAULT_BATCHES_PER_SUPERBATCH = 6104  # ~100M positions per superbatch
DEFAULT_SUPERBATCHES = 200
DEFAULT_SAVE_RATE = 10
DEFAULT_INITIAL_LR = 0.001
DEFAULT_FINAL_LR = 0.00001
DEFAULT_WDL_PROPORTION = 0.75
DEFAULT_WDL_START = 0.50
DEFAULT_WDL_END = 0.85
DEFAULT_CPU_THREADS = 4

DEFAULT_WORK_DIR = Path("/content/bullet_train_v5")
DEFAULT_DATA_DIR = Path("/content/data_v5")
DRIVE_MOUNT = Path("/content/drive")
DRIVE_BACKUP_DIR = DRIVE_MOUNT / "MyDrive" / "Rista_NNUE_v5_Checkpoints"

REQUIRED_CKPT_FILES = ("weights.bin", "momentum.bin", "velocity.bin", "quantised.bin", "log.txt")


def format_bucket_layout_rust() -> str:
    rows = []
    for r in range(8):
        chunk = ", ".join(str(x) for x in BUCKET_LAYOUT[r * 4 : (r + 1) * 4])
        rows.append(f"        {chunk},")
    return "\n".join(rows)


def format_layout_doc() -> str:
    return f"""
Rista NNUE v5 Binary Layout ({NET_ID}.nnue)
==================================================
Architecture : ({INPUT_SIZE} * {NUM_INPUT_BUCKETS} -> {HL_SIZE}) x 2 -> {NUM_OUTPUT_BUCKETS} (SCReLU, ChessBucketsMirrored<{NUM_INPUT_BUCKETS}>, MaterialCount<{NUM_OUTPUT_BUCKETS}>)
Factoriser   : l0f ({INPUT_SIZE} -> {HL_SIZE}) merged into l0w on export (l0w + l0f), both clamped to [-0.99, 0.99]
Quantization : QA = {QA}, QB = {QB}, EVAL_SCALE = {int(EVAL_SCALE)} (C++ engine uses 100)
Endianness   : Little-endian raw binary (matches bullet_lib SavedFormat)
Total Size   : {RAW_NET_BYTES:,} bytes (or {RAW_NET_BYTES + BULLET_TAIL_BYTES:,} bytes with 48-byte 'bullet'x8 padding)

Mirrored King Bucket Layout (files A-D, ranks 1-8):
  Rank 1: {list(BUCKET_LAYOUT[0:4])}
  Rank 2: {list(BUCKET_LAYOUT[4:8])}
  Rank 3: {list(BUCKET_LAYOUT[8:12])}
  Rank 4: {list(BUCKET_LAYOUT[12:16])}
  Rank 5: {list(BUCKET_LAYOUT[16:20])}
  Rank 6: {list(BUCKET_LAYOUT[20:24])}
  Rank 7: {list(BUCKET_LAYOUT[24:28])}
  Rank 8: {list(BUCKET_LAYOUT[28:32])}

Sequential Byte Offsets:
  1. l0w : int16_t[{FEATURE_SIZE} * {HL_SIZE}]  = {L0W_BYTES:>9,} bytes  (offset 0)
           Scale = QA ({QA}), bucket-feature-major [bucket * {INPUT_SIZE} + feature_idx][0..{HL_SIZE}]
           Exported as round((l0w + l0f) * {QA}); clamped to [-1.98, 1.98] -> [-505, 505].
  2. l0b : int16_t[{HL_SIZE}]                = {L0B_BYTES:>9,} bytes  (offset {L0W_BYTES})
           Scale = QA ({QA})
  3. l1w : int16_t[{NUM_OUTPUT_BUCKETS} * {2 * HL_SIZE}]         = {L1W_BYTES:>9,} bytes  (offset {L0W_BYTES + L0B_BYTES})
           Scale = QB ({QB}), transposed to bucket-major [bucket][0..{HL_SIZE} (stm), {HL_SIZE}..{2 * HL_SIZE} (ntm)]
           Weights clamped during AdamW training to [-1.98, 1.98] for AVX2 int16 safety.
  4. l1b : int16_t[{NUM_OUTPUT_BUCKETS}]                  = {L1B_BYTES:>9,} bytes  (offset {L0W_BYTES + L0B_BYTES + L1W_BYTES})
           Scale = QA * QB ({QA * QB}), one bias per material bucket 0..{NUM_OUTPUT_BUCKETS - 1}

C++ AVX2 Inference Formula:
  sum_i32 = dot(screlu(stm), l1w[bucket][0..{HL_SIZE}]) + dot(screlu(ntm), l1w[bucket][{HL_SIZE}..{2 * HL_SIZE}])
  eval_cp = ((sum_i32 / QA + int32_t(l1b[bucket])) * EVAL_SCALE) / (QA * QB)
""".strip()


def format_colab_instructions() -> str:
    return f"""
=== Google Colab Cell Instructions ===

Cell 1 — Mount Drive & Clone/Update Repo (or upload tools/colab_bullet_train_v5.py):
  from google.colab import drive
  drive.mount('/content/drive')
  !git clone https://github.com/<your-user>/Rista_beta_3.7.git /content/Rista
  %cd /content/Rista

Cell 2 — Fast Smoke Test (verifies CUDA, Rust build, dataset + val streaming, and {NET_ID}.nnue export):
  !python tools/colab_bullet_train_v5.py --smoke

Cell 3 — Full Training (1B train + 5M val, 200 superbatches, Cosine LR 1e-3 -> 1e-5, LinearWDL 0.50 -> 0.85, save every 10 SB):
  !python tools/colab_bullet_train_v5.py

Optional Flags for L4 / A100 or Custom Schedules:
  !python tools/colab_bullet_train_v5.py --threads 6 --val-freq 512
  !python tools/colab_bullet_train_v5.py --positions 500000000 --superbatches 150
""".strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Train Rista NNUE v5 ((768*8->{HL_SIZE})x2->8 SCReLU, ChessBucketsMirrored<8> + l0f, "
            "MaterialCount<8>) with jw1912/bullet on Google Colab."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode_group = parser.add_argument_group("Mode & Info")
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke-test mode (1M train + 100K val positions, 2 tiny superbatches) to verify build & export.",
    )
    mode_group.add_argument(
        "--print-layout",
        "--inspect-layout",
        dest="print_layout",
        action="store_true",
        help=f"Print exact {NET_ID}.nnue binary layout and exit.",
    )
    mode_group.add_argument(
        "--print-colab-instructions",
        action="store_true",
        help="Print copy-pasteable Google Colab cell commands and exit.",
    )

    data_group = parser.add_argument_group("Dataset & Validation")
    data_group.add_argument(
        "--positions",
        type=int,
        default=DEFAULT_TARGET_POSITIONS,
        help="Total training positions to stream from HuggingFace shards (~1B recommended).",
    )
    data_group.add_argument(
        "--dataset-urls",
        nargs="+",
        default=DEFAULT_DATASET_URLS,
        help="One or more .bullet.bin.zst shard URLs for training.",
    )
    data_group.add_argument(
        "--val-positions",
        type=int,
        default=DEFAULT_VAL_POSITIONS,
        help="Validation positions to stream from --val-url (0 disables validation test_set).",
    )
    data_group.add_argument(
        "--val-url",
        default=DEFAULT_VAL_URL,
        help="Disjoint .bullet.bin.zst shard URL for validation test_set.",
    )
    data_group.add_argument(
        "--val-freq",
        type=int,
        default=DEFAULT_VAL_FREQ,
        help="Run validation loss every N batches when validation is enabled.",
    )

    sched_group = parser.add_argument_group("Training Schedule")
    sched_group.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Mini-batch size.")
    sched_group.add_argument(
        "--batches-per-superbatch",
        type=int,
        default=DEFAULT_BATCHES_PER_SUPERBATCH,
        help="Batches per superbatch (6104 * 16384 ~= 100M positions).",
    )
    sched_group.add_argument(
        "--superbatches",
        type=int,
        default=DEFAULT_SUPERBATCHES,
        help="Total superbatches to train.",
    )
    sched_group.add_argument(
        "--save-rate",
        type=int,
        default=DEFAULT_SAVE_RATE,
        help="Checkpoint & .nnue export interval (superbatches).",
    )
    sched_group.add_argument(
        "--lr-scheduler",
        choices=("cosine", "exponential", "step"),
        default="cosine",
        help="Learning rate decay schedule.",
    )
    sched_group.add_argument("--initial-lr", type=float, default=DEFAULT_INITIAL_LR, help="Initial learning rate.")
    sched_group.add_argument("--final-lr", type=float, default=DEFAULT_FINAL_LR, help="Final learning rate (cosine/exponential).")
    sched_group.add_argument("--lr-step-size", type=int, default=20, help="Superbatch interval for step LR decay.")
    sched_group.add_argument("--lr-gamma", type=float, default=0.3, help="Multiplicative factor for step LR decay.")
    sched_group.add_argument(
        "--wdl-scheduler",
        choices=("constant", "linear"),
        default="linear",
        help="WDL vs centipawn score blending schedule.",
    )
    sched_group.add_argument("--wdl-proportion", type=float, default=DEFAULT_WDL_PROPORTION, help="Constant WDL weight.")
    sched_group.add_argument("--wdl-start", type=float, default=DEFAULT_WDL_START, help="Initial WDL weight for linear scheduler.")
    sched_group.add_argument("--wdl-end", type=float, default=DEFAULT_WDL_END, help="Final WDL weight for linear scheduler.")
    sched_group.add_argument("--eval-scale", type=float, default=EVAL_SCALE, help="Evaluation scale (cp per unit logit).")
    sched_group.add_argument("--threads", type=int, default=DEFAULT_CPU_THREADS, help="CPU dataloader threads.")

    path_group = parser.add_argument_group("Paths & Persistence")
    path_group.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Working directory for bullet & checkpoints.")
    path_group.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory for streamed train.data & val.data.")
    path_group.add_argument(
        "--output-nnue",
        type=Path,
        default=None,
        help=f"Output path for final quantized .nnue file (default: <work-dir>/{NET_ID}.nnue).",
    )
    path_group.add_argument("--no-drive", action="store_true", help="Disable Google Drive mounting and backup.")
    path_group.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore existing local/Drive checkpoints and start training from superbatch 1.",
    )

    if argv is None and "ipykernel" in sys.modules:
        args, _ = parser.parse_known_args(argv)
    else:
        args = parser.parse_args(argv)

    if args.smoke:
        args.positions = 1_000_000
        if args.val_positions > 0:
            args.val_positions = 100_000
        args.val_freq = 32
        args.batch_size = 4096
        args.batches_per_superbatch = 64
        args.superbatches = 2
        args.save_rate = 1

    if args.positions < len(args.dataset_urls):
        parser.error(f"--positions ({args.positions}) must be >= number of dataset URLs ({len(args.dataset_urls)})")
    if args.val_positions < 0:
        parser.error("--val-positions must be >= 0")
    if args.val_freq <= 0:
        parser.error("--val-freq must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.batches_per_superbatch <= 0:
        parser.error("--batches-per-superbatch must be positive")
    if args.superbatches <= 0:
        parser.error("--superbatches must be positive")
    if args.save_rate <= 0:
        parser.error("--save-rate must be positive")
    if args.threads <= 0:
        parser.error("--threads must be positive")
    if args.initial_lr <= 0 or args.final_lr <= 0:
        parser.error("--initial-lr and --final-lr must be positive")
    if args.lr_step_size <= 0:
        parser.error("--lr-step-size must be positive")
    if args.lr_gamma <= 0:
        parser.error("--lr-gamma must be positive")
    if not (0.0 <= args.wdl_proportion <= 1.0):
        parser.error("--wdl-proportion must be in [0.0, 1.0]")
    if not (0.0 <= args.wdl_start <= 1.0) or not (0.0 <= args.wdl_end <= 1.0):
        parser.error("--wdl-start and --wdl-end must be in [0.0, 1.0]")
    if args.eval_scale <= 0:
        parser.error("--eval-scale must be positive")

    args.net_id = f"{NET_ID}_smoke" if args.smoke else NET_ID
    if args.output_nnue is None:
        args.output_nnue = args.work_dir / f"{NET_ID}.nnue"

    return args


def run(cmd: str, env: dict | None = None, check: bool = True) -> int:
    print(f"\n$ {cmd}", flush=True)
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


def mount_drive(no_drive: bool) -> bool:
    if no_drive:
        print("[Drive] Disabled via --no-drive.")
        return False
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
    if shutil.which("zstd") is None:
        print("[Deps] Installing zstd & curl...")
        run("apt-get update -qq && apt-get install -y -qq zstd curl", env=env)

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


def build_lr_scheduler_rust(args: argparse.Namespace) -> str:
    if args.lr_scheduler == "cosine":
        return f"""lr::CosineDecayLR {{
            initial_lr: {args.initial_lr}f32,
            final_lr: {args.final_lr}f32,
            final_superbatch: end_superbatch,
        }}"""
    if args.lr_scheduler == "exponential":
        return f"""lr::ExponentialDecayLR {{
            initial_lr: {args.initial_lr}f32,
            final_lr: {args.final_lr}f32,
            final_superbatch: end_superbatch,
        }}"""
    return f"""lr::StepLR {{
            start: {args.initial_lr}f32,
            gamma: {args.lr_gamma}f32,
            step: {args.lr_step_size},
        }}"""


def build_wdl_scheduler_rust(args: argparse.Namespace) -> str:
    if args.wdl_scheduler == "linear":
        return f"wdl::LinearWDL {{ start: {args.wdl_start}f32, end: {args.wdl_end}f32 }}"
    return f"wdl::ConstantWDL {{ value: {args.wdl_proportion}f32 }}"


def generate_main_rs(args: argparse.Namespace) -> str:
    lr_expr = build_lr_scheduler_rust(args)
    wdl_expr = build_wdl_scheduler_rust(args)
    net_id = getattr(args, "net_id", NET_ID)
    bucket_rows = format_bucket_layout_rust()

    return f"""use bullet_lib::{{
    game::{{
        inputs::{{ChessBucketsMirrored, get_num_buckets}},
        outputs::MaterialCount,
    }},
    nn::{{
        InitSettings, Shape,
        optimiser::{{AdamW, AdamWParams}},
    }},
    trainer::{{
        save::SavedFormat,
        schedule::{{TrainingSchedule, TrainingSteps, lr, wdl}},
        settings::{{LocalSettings, TestDataset}},
    }},
    value::{{ValueTrainerBuilder, loader::DirectSequentialDataLoader}},
}};

const HL_SIZE: usize = {HL_SIZE};
const NUM_OUTPUT_BUCKETS: usize = {NUM_OUTPUT_BUCKETS};

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
{bucket_rows}
];

const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);

fn main() {{
    let dataset_path = std::env::var("DATASET_PATH").expect("DATASET_PATH env var must be set");
    let output_dir = std::env::var("OUTPUT_DIR").expect("OUTPUT_DIR env var must be set");
    let start_superbatch: usize = std::env::var("START_SUPERBATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let end_superbatch: usize = {args.superbatches};

    if start_superbatch > end_superbatch {{
        println!("Training already completed (start_superbatch={{start_superbatch}} > end_superbatch={{end_superbatch}}).");
        return;
    }}

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            // Merge l0f factoriser weights (768 -> HL_SIZE) into each of the K=8 bucketed l0w tables
            SavedFormat::id("l0w")
                .transform(|store, weights| {{
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                }})
                .round()
                .quantise::<i16>({QA}),
            SavedFormat::id("l0b").round().quantise::<i16>({QA}),
            // Transpose l1w to [bucket][2 * HL_SIZE] for contiguous AVX2 inference
            SavedFormat::id("l1w").round().quantise::<i16>({QB}).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>({QA * QB}),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {{
            // Input layer factoriser (768 -> HL_SIZE), zero-initialised and shared across all K=8 buckets
            let l0f = builder.new_weights("l0f", Shape::new(HL_SIZE, {INPUT_SIZE}), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(NUM_INPUT_BUCKETS);

            // Bucketed input layer weights (768 * K -> HL_SIZE)
            let mut l0 = builder.new_affine("l0", {INPUT_SIZE} * NUM_INPUT_BUCKETS, HL_SIZE);
            l0.weights = l0.weights + expanded_factoriser;

            // Output layer weights
            let l1 = builder.new_affine("l1", 2 * HL_SIZE, NUM_OUTPUT_BUCKETS);

            // Inference
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        }});

    // Clamp l0w & l0f to [-0.99, 0.99] so merged (l0w + l0f) stays in [-1.98, 1.98] (int16 QA=255 safe)
    let l0_clamped = AdamWParams {{
        min_weight: -0.99,
        max_weight: 0.99,
        ..Default::default()
    }};
    trainer.optimiser.set_params_for_weight("l0w", l0_clamped);
    trainer.optimiser.set_params_for_weight("l0f", l0_clamped);

    // Clamp l1w to [-1.98, 1.98] to prevent int16_t overflow in AVX2 (x * w) * x with QA=255
    let l1_clamped = AdamWParams {{
        min_weight: -1.98,
        max_weight: 1.98,
        ..Default::default()
    }};
    trainer.optimiser.set_params_for_weight("l1w", l1_clamped);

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
        net_id: "{net_id}".to_string(),
        eval_scale: {args.eval_scale}f32,
        steps: TrainingSteps {{
            batch_size: {args.batch_size},
            batches_per_superbatch: {args.batches_per_superbatch},
            start_superbatch,
            end_superbatch,
        }},
        wdl_scheduler: {wdl_expr},
        lr_scheduler: {lr_expr},
        save_rate: {args.save_rate},
    }};

    let test_set = std::env::var("VAL_DATASET_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| TestDataset {{
            path: Box::leak(s.into_boxed_str()),
            freq: {args.val_freq},
        }});

    let settings = LocalSettings {{
        threads: {args.threads},
        test_set,
        output_directory: Box::leak(output_dir.into_boxed_str()),
        batch_queue_size: 32,
    }};

    let dataloader = DirectSequentialDataLoader::new(&[dataset_path.as_str()]);
    trainer.run(&schedule, &settings, &dataloader);
}}
"""


def setup_bullet_trainer(env: dict, args: argparse.Namespace) -> Path:
    work_dir: Path = args.work_dir
    bullet_dir = work_dir / "bullet"
    trainer_dir = work_dir / "train_rista_v5"
    ckpt_dir = work_dir / "checkpoints"

    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if not bullet_dir.exists():
        print("[Bullet] Cloning jw1912/bullet...")
        run(f"git clone --depth 1 https://github.com/jw1912/bullet.git '{bullet_dir}'", env=env)
    else:
        print("[Bullet] Using existing repo at", bullet_dir)

    (trainer_dir / "src").mkdir(parents=True, exist_ok=True)

    cargo_toml = f"""[package]
name = "train_rista_v5"
version = "0.1.0"
edition = "2024"

[dependencies]
bullet_lib = {{ path = "{bullet_dir}/crates/bullet_lib", features = ["cuda"] }}
"""
    (trainer_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (trainer_dir / "src" / "main.rs").write_text(generate_main_rs(args), encoding="utf-8")

    print("[Build] Compiling train_rista_v5 (--release, CUDA)...")
    run(f"cd '{trainer_dir}' && cargo build --release", env=env)
    binary = trainer_dir / "target" / "release" / "train_rista_v5"
    if not binary.exists():
        raise RuntimeError(f"Expected binary not found at {binary}")
    print(f"[Build] Ready: {binary}")
    return binary


def stream_shards(
    env: dict,
    out_file: Path,
    urls: list[str],
    total_positions: int,
    label: str,
) -> Path:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    record_size = 32
    positions_per_shard = total_positions // len(urls)
    target_bytes_total = positions_per_shard * len(urls) * record_size

    if out_file.exists() and out_file.stat().st_size == target_bytes_total:
        print(f"[{label}] Reusing existing dataset ({out_file.stat().st_size / 1e9:.2f} GB): {out_file}")
        return out_file

    tmp_file = out_file.with_suffix(".data.tmp")
    if tmp_file.exists():
        tmp_file.unlink()

    bytes_per_shard = positions_per_shard * record_size
    print(
        f"[{label}] Streaming {positions_per_shard * len(urls):,} Standard Chess positions "
        f"({target_bytes_total / 1e9:.2f} GB) across {len(urls)} shard(s)..."
    )

    max_retries = 3
    for idx, url in enumerate(urls, start=1):
        part_file = out_file.parent / f"{out_file.stem}_shard_{idx}.data"
        print(f"[{label}] Shard {idx}/{len(urls)}: {url}")

        for attempt in range(1, max_retries + 1):
            if part_file.exists():
                part_file.unlink()

            # Do not use `set -o pipefail`: when `head -c` closes the pipe after
            # reading `bytes_per_shard`, `zstd` and `curl` exit non-zero on EPIPE.
            # Exact byte count verifies stream integrity.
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
                        f"  [{label}] Shard {idx} progress: {written / 1e9:.2f} / {bytes_per_shard / 1e9:.2f} GB ({pct:.1f}%)",
                        flush=True,
                    )
                    last_report = time.time()

            _, stderr_out = proc.communicate()
            actual = part_file.stat().st_size if part_file.exists() else 0
            if actual == bytes_per_shard:
                break

            print(
                f"  [{label}] Attempt {attempt}/{max_retries} incomplete "
                f"(got {actual:,} / {bytes_per_shard:,} bytes). "
                f"stderr: {(stderr_out or '').strip()[:300]}",
                flush=True,
            )
            if attempt == max_retries:
                raise RuntimeError(
                    f"{label} shard {idx} failed after {max_retries} attempts: got {actual} bytes, expected {bytes_per_shard}"
                )
            time.sleep(3.0)

        with open(tmp_file, "ab") as dst, open(part_file, "rb") as src:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        part_file.unlink()

    tmp_file.rename(out_file)
    print(f"[{label}] Dataset ready: {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
    return out_file


def download_datasets(env: dict, args: argparse.Namespace) -> tuple[Path, Path | None]:
    data_dir: Path = args.data_dir
    train_path = stream_shards(env, data_dir / "train.data", args.dataset_urls, args.positions, "TrainData")

    val_path: Path | None = None
    if args.val_positions > 0:
        val_path = stream_shards(env, data_dir / "val.data", [args.val_url], args.val_positions, "ValData")
    else:
        print("[ValData] Validation test_set disabled (--val-positions 0).")

    return train_path, val_path


def is_complete_checkpoint(ckpt_dir: Path) -> bool:
    return all((ckpt_dir / fname).is_file() and (ckpt_dir / fname).stat().st_size > 0 for fname in REQUIRED_CKPT_FILES)


def find_checkpoints(search_dir: Path, net_id: str = NET_ID) -> list[tuple[int, Path]]:
    if not search_dir.exists():
        return []
    pattern = re.compile(rf"^{re.escape(net_id)}-(\d+)$")
    found: list[tuple[int, Path]] = []
    for entry in search_dir.iterdir():
        if not entry.is_dir():
            continue
        m = pattern.match(entry.name)
        if not m:
            continue
        if is_complete_checkpoint(entry):
            found.append((int(m.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def find_latest_checkpoint(search_dir: Path, net_id: str = NET_ID) -> tuple[int, Path] | None:
    found = find_checkpoints(search_dir, net_id=net_id)
    return found[-1] if found else None


def verify_nnue_binary(nnue_path: Path) -> dict[str, tuple[int, int]]:
    """Verify Bullet quantised.bin / .nnue layout, optional 48-byte 'bullet'x8 tail padding, and int16_t bounds."""
    raw = nnue_path.read_bytes()
    actual_bytes = len(raw)
    valid_sizes = (RAW_NET_BYTES, RAW_NET_BYTES + BULLET_TAIL_BYTES)
    if actual_bytes not in valid_sizes:
        raise RuntimeError(
            f"Unexpected NNUE binary size at {nnue_path}: "
            f"got {actual_bytes:,} bytes, expected {RAW_NET_BYTES:,} or {RAW_NET_BYTES + BULLET_TAIL_BYTES:,} bytes."
        )

    if actual_bytes == RAW_NET_BYTES + BULLET_TAIL_BYTES:
        tail = raw[RAW_NET_BYTES:]
        if tail != BULLET_TAIL_MAGIC:
            raise RuntimeError(
                f"Unexpected 48-byte tail padding in {nnue_path}: expected {BULLET_TAIL_MAGIC!r}, got {tail!r}"
            )

    vals = array.array("h")
    vals.frombytes(raw[:RAW_NET_BYTES])
    if sys.byteorder != "little":
        vals.byteswap()

    n_l0w = FEATURE_SIZE * HL_SIZE
    n_l0b = HL_SIZE
    n_l1w = NUM_OUTPUT_BUCKETS * (2 * HL_SIZE)
    n_l1b = NUM_OUTPUT_BUCKETS

    off = 0
    l0w = vals[off : off + n_l0w]
    off += n_l0w
    l0b = vals[off : off + n_l0b]
    off += n_l0b
    l1w = vals[off : off + n_l1w]
    off += n_l1w
    l1b = vals[off : off + n_l1b]

    l0w_min, l0w_max = min(l0w), max(l0w)
    l0b_min, l0b_max = min(l0b), max(l0b)
    l1w_min, l1w_max = min(l1w), max(l1w)
    l1b_min, l1b_max = min(l1b), max(l1b)

    if l0w_min == 0 and l0w_max == 0:
        raise RuntimeError(f"Invalid NNUE binary {nnue_path}: l0w is all zeros.")
    if l1w_min == 0 and l1w_max == 0:
        raise RuntimeError(f"Invalid NNUE binary {nnue_path}: l1w is all zeros.")

    max_l0_q = min(32767, round(1.98 * QA) + 1)
    if l0w_min < -max_l0_q or l0w_max > max_l0_q:
        raise RuntimeError(
            f"l0w out of clamped int16_t range [-{max_l0_q}, {max_l0_q}]: [{l0w_min}, {l0w_max}]"
        )

    max_l1_q = min(32767, round(1.98 * QB) + 1)
    if l1w_min < -max_l1_q or l1w_max > max_l1_q:
        raise RuntimeError(
            f"l1w out of clamped int16_t range [-{max_l1_q}, {max_l1_q}]: [{l1w_min}, {l1w_max}]"
        )

    return {
        "l0w": (l0w_min, l0w_max),
        "l0b": (l0b_min, l0b_max),
        "l1w": (l1w_min, l1w_max),
        "l1b": (l1b_min, l1b_max),
    }


def write_clean_nnue(src_quantised_bin: Path, dst_nnue: Path) -> dict[str, tuple[int, int]]:
    """Verify quantised.bin and write exact RAW_NET_BYTES (9,463,312 bytes) without tail padding."""
    stats = verify_nnue_binary(src_quantised_bin)
    raw = src_quantised_bin.read_bytes()[:RAW_NET_BYTES]
    dst_nnue.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_nnue.with_suffix(".nnue.tmp")
    tmp_dst.write_bytes(raw)
    tmp_dst.replace(dst_nnue)
    return stats


def export_periodic_checkpoints(
    ckpt_dir: Path,
    exports_dir: Path,
    drive_enabled: bool,
    net_id: str = NET_ID,
) -> list[Path]:
    exported: list[Path] = []
    exports_dir.mkdir(parents=True, exist_ok=True)
    drive_exports_dir = DRIVE_BACKUP_DIR / "exports"
    if drive_enabled:
        drive_exports_dir.mkdir(parents=True, exist_ok=True)

    for sb, ckpt_path in find_checkpoints(ckpt_dir, net_id=net_id):
        out_name = f"{net_id}_sb{sb:03d}.nnue"
        local_nnue = exports_dir / out_name
        if not local_nnue.exists() or local_nnue.stat().st_size != RAW_NET_BYTES:
            stats = write_clean_nnue(ckpt_path / "quantised.bin", local_nnue)
            print(
                f"\n[Export] Checkpoint sb={sb:03d} -> {local_nnue.name} "
                f"({RAW_NET_BYTES:,} bytes, l0w={stats['l0w']}, l1w={stats['l1w']})",
                flush=True,
            )

        if drive_enabled:
            drive_nnue = drive_exports_dir / out_name
            if not drive_nnue.exists() or drive_nnue.stat().st_size != RAW_NET_BYTES:
                shutil.copy2(local_nnue, drive_nnue)
                print(f"[Backup] Exported '{out_name}' to Google Drive.", flush=True)

        exported.append(local_nnue)
    return exported


def sync_checkpoints_to_drive(
    ckpt_dir: Path,
    exports_dir: Path,
    drive_enabled: bool,
    net_id: str = NET_ID,
) -> None:
    export_periodic_checkpoints(ckpt_dir, exports_dir, drive_enabled, net_id=net_id)
    if not drive_enabled or not ckpt_dir.exists():
        return
    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for entry in ckpt_dir.iterdir():
        if not entry.is_dir() or not is_complete_checkpoint(entry):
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


def export_final_nnue(
    ckpt_dir: Path, output_nnue: Path, drive_enabled: bool, net_id: str = NET_ID
) -> Path | None:
    latest = find_latest_checkpoint(ckpt_dir, net_id=net_id)
    if latest is None:
        print("[Export] No completed checkpoint found to export.")
        return None

    sb, ckpt_path = latest
    stats = write_clean_nnue(ckpt_path / "quantised.bin", output_nnue)
    print(
        f"[Export] Final superbatch {sb} -> {output_nnue} "
        f"({RAW_NET_BYTES:,} bytes, verified: "
        f"l0w={stats['l0w']}, l0b={stats['l0b']}, l1w={stats['l1w']}, l1b={stats['l1b']})"
    )

    if drive_enabled:
        DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        drive_nnue = DRIVE_BACKUP_DIR / output_nnue.name
        shutil.copy2(output_nnue, drive_nnue)
        print(f"[Export] Copied to Google Drive: {drive_nnue}")

    return output_nnue


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.print_layout:
        print(format_layout_doc())
        return
    if args.print_colab_instructions:
        print(format_colab_instructions())
        return

    print(format_layout_doc())
    print()

    ckpt_dir = args.work_dir / "checkpoints"
    exports_dir = args.work_dir / "exports"
    drive_enabled = mount_drive(args.no_drive)
    env = setup_cuda_env()
    env = install_deps(env)
    binary = setup_bullet_trainer(env, args)
    train_path, val_path = download_datasets(env, args)

    start_superbatch = 1
    resume_ckpt = ""

    if not args.fresh:
        local_latest = find_latest_checkpoint(ckpt_dir, net_id=args.net_id)
        drive_latest = find_latest_checkpoint(DRIVE_BACKUP_DIR, net_id=args.net_id) if drive_enabled else None

        if local_latest and drive_latest:
            chosen = local_latest if local_latest[0] >= drive_latest[0] else drive_latest
        else:
            chosen = local_latest or drive_latest

        if chosen is not None:
            sb, ckpt_path = chosen
            if ckpt_path.parent != ckpt_dir:
                local_copy = ckpt_dir / ckpt_path.name
                if not local_copy.exists():
                    print(f"[Resume] Restoring '{ckpt_path.name}' from Drive to local SSD...")
                    shutil.copytree(ckpt_path, local_copy)
                ckpt_path = local_copy
            start_superbatch = sb + 1
            resume_ckpt = str(ckpt_path)
            print(f"[Resume] Found checkpoint at superbatch {sb}. Next superbatch: {start_superbatch}")
    else:
        print("[Resume] --fresh specified; starting from superbatch 1.")

    train_env = env.copy()
    train_env["DATASET_PATH"] = str(train_path)
    train_env["VAL_DATASET_PATH"] = str(val_path) if val_path is not None else ""
    train_env["OUTPUT_DIR"] = str(ckpt_dir)
    train_env["START_SUPERBATCH"] = str(start_superbatch)
    train_env["RESUME_CHECKPOINT"] = resume_ckpt

    stop_sync = threading.Event()

    def backup_loop() -> None:
        while not stop_sync.wait(30.0):
            try:
                sync_checkpoints_to_drive(ckpt_dir, exports_dir, drive_enabled, net_id=args.net_id)
            except Exception as exc:
                print(f"\n[Backup] Warning: {exc}", flush=True)

    sync_thread = threading.Thread(target=backup_loop, daemon=True)
    sync_thread.start()

    t0 = time.time()
    try:
        print(f"\n[Train] Starting {args.net_id} (superbatches {start_superbatch}..={args.superbatches})...")
        run(f"'{binary}'", env=train_env)
    finally:
        stop_sync.set()
        sync_thread.join(timeout=5.0)
        sync_checkpoints_to_drive(ckpt_dir, exports_dir, drive_enabled, net_id=args.net_id)

    elapsed = time.time() - t0
    print(f"\n[Done] Training finished in {elapsed / 60:.1f} minutes.")
    export_final_nnue(ckpt_dir, args.output_nnue, drive_enabled, net_id=args.net_id)


if __name__ == "__main__":
    main()
