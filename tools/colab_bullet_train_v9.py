#!/usr/bin/env python3
"""
Rista NNUE V9 (Deep Pairwise) - Colab A100 Rust CUDA Trainer (jw1912/bullet).

Architecture:
  (768*8 -> 512)x2 -> Pairwise CReLU (256+256=512)
  -> L1 (512 -> 16, 8 output buckets, int8 Q=64)
  -> Dual Activation (SCReLU + CReLU -> 32)
  -> L2 (32 -> 32, 8 output buckets, f32 CReLU)
  -> L3 (32 -> 1, 8 output buckets, f32) -> * 100.0 cp

Usage on Google Colab (A100 80GB):
  python tools/colab_bullet_train_v9.py --smoke
  python tools/colab_bullet_train_v9.py --drive-dir /content/drive/MyDrive/Rista_V9
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

V9_MAGIC = b"RSTNNV9\x00"
V9_VERSION = 9
NUM_INPUT_BUCKETS = 8
FT_SIZE = 512
L1_IN = FT_SIZE  # 256 STM + 256 NTM
L1_OUT = 16
L2_IN = L1_OUT * 2  # 32 (SCReLU + CReLU)
L2_OUT = 32
NUM_OUTPUT_BUCKETS = 8
QA = 255
Q_L1 = 64
DEFAULT_NETWORK_SCALE = 100.0

SHARD_URLS = [
    "https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-05-may-2tb7p.v6.min.relabel-BT4-tf13tune.binpack",
    "https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-06-jun-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack",
    "https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-11-nov-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack",
]

RUST_CARGO_TOML = """\
[package]
name = "rista_v9_trainer"
version = "0.1.0"
edition = "2021"

[dependencies]
bullet_lib = { path = "/content/bullet/crates/bullet_lib", features = ["cuda"] }
"""

RUST_MAIN_RS = """\
use bullet_lib::{
    game::{inputs::ChessBucketsMirrored, outputs::MaterialCount},
    nn::optimiser::AdamW,
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::sfbinpack::{MoveType, PieceType, SfBinpackLoader, TrainingDataEntry},
    },
};

const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];

fn binpack_filter(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_dir = args.get(1).expect("Usage: rista_v9_trainer <out_dir> <superbatches> <binpack1> [binpack2...]");
    let superbatches: usize = args
        .get(2)
        .expect("Missing superbatches")
        .parse()
        .expect("Invalid superbatches");
    let data_paths: Vec<&str> = args.iter().skip(3).map(String::as_str).collect();
    assert!(!data_paths.is_empty(), "Provide at least one .binpack path");

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<8>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().power_error(target, 2.5))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", 768 * 8, 512);
            let l1 = builder.new_affine("l1", 512, 8 * 16);
            let l2 = builder.new_affine("l2", 32, 8 * 32);
            let l3 = builder.new_affine("l3", 32, 8);

            let stm_ft = l0.forward(stm_inputs).crelu().pairwise_mul();
            let ntm_ft = l0.forward(ntm_inputs).crelu().pairwise_mul();
            let ft_out = stm_ft.concat(ntm_ft);

            let l1_pre = l1.forward(ft_out).select(output_buckets).crelu();
            let l1_screlu = l1_pre * l1_pre;
            let l1_dual = l1_screlu.concat(l1_pre);

            let l2_out = l2.forward(l1_dual).select(output_buckets).crelu();
            l3.forward(l2_out).select(output_buckets)
        });

    let start_sb: usize = std::env::var("START_SUPERBATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);

    if let Ok(ckpt_path) = std::env::var("RESUME_CHECKPOINT") {
        if !ckpt_path.is_empty() {
            let opt_subdir = format!("{ckpt_path}/optimiser_state");
            let load_dir = if std::path::Path::new(&opt_subdir).join("weights.bin").exists() {
                opt_subdir
            } else {
                ckpt_path.clone()
            };
            println!("Resuming optimiser & weights from checkpoint: {load_dir} (start_sb={start_sb})");
            trainer
                .optimiser
                .load_from_checkpoint(&load_dir)
                .expect("Failed to load checkpoint");
        }
    }

    let schedule = TrainingSchedule {
        net_id: "rista_v9".to_string(),
        eval_scale: 325.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch: start_sb,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::LinearWDL {
            start: 0.25,
            end: 0.55,
        },
        lr_scheduler: lr::Warmup {
            inner: lr::CosineDecayLR {
                initial_lr: 0.001,
                final_lr: 0.00001,
                final_superbatch: superbatches,
            },
            warmup_batches: 1000,
        },
        save_rate: 25,
    };

    let settings = LocalSettings {
        threads: 4,
        test_set: None,
        output_directory: out_dir,
        batch_queue_size: 64,
    };

    let data_loader = SfBinpackLoader::new_concat_multiple(&data_paths, 1024, 4, binpack_filter);
    trainer.run(&schedule, &settings, &data_loader);
}
"""


def expected_v9_payload_size() -> int:
    return (
        (768 * NUM_INPUT_BUCKETS * FT_SIZE * 2)  # l0w (int16)
        + (FT_SIZE * 2)                          # l0b (int16)
        + (NUM_OUTPUT_BUCKETS * L1_IN * L1_OUT)  # l1w (int8)
        + (NUM_OUTPUT_BUCKETS * L1_OUT * 4)      # l1b (f32)
        + (NUM_OUTPUT_BUCKETS * L2_OUT * L2_IN * 4)  # l2w (f32)
        + (NUM_OUTPUT_BUCKETS * L2_OUT * 4)      # l2b (f32)
        + (NUM_OUTPUT_BUCKETS * L2_OUT * 4)      # l3w (f32)
        + (NUM_OUTPUT_BUCKETS * 4)               # l3b (f32)
    )


def pack_v9_nnue(raw_payload: bytes, out_path: Path, network_scale: float = DEFAULT_NETWORK_SCALE) -> None:
    expected = expected_v9_payload_size()
    # Bullet pads quantised.bin to a 64-byte multiple.
    if expected < len(raw_payload) <= expected + 63 and len(raw_payload) % 64 == 0:
        raw_payload = raw_payload[:expected]
    if len(raw_payload) != expected:
        raise ValueError(f"Payload size mismatch: got {len(raw_payload)} bytes, expected {expected}")

    crc = zlib.crc32(raw_payload) & 0xFFFFFFFF
    header = struct.pack(
        "<8sIIIIIIIIfI16s",
        V9_MAGIC,
        V9_VERSION,
        NUM_INPUT_BUCKETS,
        FT_SIZE,
        L1_OUT,
        L2_OUT,
        NUM_OUTPUT_BUCKETS,
        QA,
        Q_L1,
        float(network_scale),
        crc,
        b"\x00" * 16,
    )
    assert len(header) == 64
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + raw_payload)
    print(f"[PACK] Wrote {out_path} ({len(header) + len(raw_payload):,} bytes, crc32=0x{crc:08x})")


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"[CMD] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def setup_bullet(bullet_dir: Path, trainer_dir: Path) -> None:
    if not bullet_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/jw1912/bullet.git", str(bullet_dir)])

    trainer_dir.mkdir(parents=True, exist_ok=True)
    (trainer_dir / "Cargo.toml").write_text(RUST_CARGO_TOML, encoding="utf-8")
    src_dir = trainer_dir / "src"
    src_dir.mkdir(exist_ok=True)
    (src_dir / "main.rs").write_text(RUST_MAIN_RS, encoding="utf-8")

    env = os.environ.copy()
    if not env.get("CUDA_PATH"):
        if Path("/usr/local/cuda").exists():
            env["CUDA_PATH"] = "/usr/local/cuda"
        else:
            nvcc = shutil.which("nvcc")
            if nvcc:
                env["CUDA_PATH"] = str(Path(nvcc).resolve().parent.parent)
    run(["cargo", "build", "--release"], cwd=trainer_dir, env=env)


def trim_binpack_to_complete_chunks(path: Path) -> None:
    """Truncate a partial .binpack download at the last complete BINP chunk boundary."""
    n = path.stat().st_size
    pos = 0
    with path.open("r+b") as f:
        while pos + 8 <= n:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8 or hdr[:4] != b"BINP":
                break
            chunk_len = int.from_bytes(hdr[4:8], "little")
            if pos + 8 + chunk_len > n:
                break
            pos += 8 + chunk_len
        if pos == 0:
            raise RuntimeError(f"No complete BINP chunk found in {path}")
        if pos < n:
            f.truncate(pos)
            print(f"[SMOKE] Trimmed {path.name} to {pos:,} bytes (complete BINP chunks)")


def prepare_data(data_dir: Path, smoke: bool) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    urls = SHARD_URLS[:1] if smoke else SHARD_URLS
    binpacks: list[Path] = []
    for url in urls:
        name = Path(url).name
        if smoke:
            name = f"smoke_{name}"
        binpack_path = data_dir / name
        part_path = data_dir / f"{name}.part"
        if not binpack_path.exists() or binpack_path.stat().st_size == 0:
            if smoke:
                # Download first ~128 MB to .part, trim to complete BINP chunk boundary, then atomically rename.
                run(["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-r", "0-134217727", "-o", str(part_path), url])
                trim_binpack_to_complete_chunks(part_path)
            else:
                run(["curl", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", str(part_path), url])
            part_path.replace(binpack_path)
        binpacks.append(binpack_path)
    return binpacks


def is_resumable_ckpt(ckpt_path: Path) -> bool:
    if not (ckpt_path / "quantised.bin").is_file():
        return False
    opt_dir = ckpt_path / "optimiser_state"
    base = opt_dir if opt_dir.is_dir() else ckpt_path
    return all((base / fname).is_file() for fname in ("weights.bin", "momentum.bin", "velocity.bin"))


def find_latest_resumable_ckpt(root_dir: Path) -> tuple[int, Path] | None:
    if not root_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for entry in root_dir.iterdir():
        if not entry.is_dir():
            continue
        m = re.fullmatch(r"rista_v9-(\d+)", entry.name)
        if not m:
            continue
        sb_num = int(m.group(1))
        if is_resumable_ckpt(entry) and (best is None or sb_num > best[0]):
            best = (sb_num, entry)
    return best


def sync_checkpoints_to_drive(ckpt_dir: Path, drive_ckpt_dir: Path) -> None:
    drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
    for entry in sorted(ckpt_dir.iterdir()):
        if not entry.is_dir() or not re.fullmatch(r"rista_v9-\d+", entry.name):
            continue
        if not is_resumable_ckpt(entry):
            continue
        dst = drive_ckpt_dir / entry.name
        if is_resumable_ckpt(dst):
            continue
        tmp_dst = drive_ckpt_dir / f".{entry.name}.tmp"
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst, ignore_errors=True)
        shutil.copytree(entry, tmp_dst)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        tmp_dst.rename(dst)
        print(f"\n[DRIVE] Synced checkpoint '{entry.name}' to {drive_ckpt_dir}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Rista NNUE V9 Colab A100 Trainer")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/rista_v9_work"))
    parser.add_argument("--bullet-dir", type=Path, default=Path("/content/bullet"))
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--superbatches", type=int, default=250)
    parser.add_argument("--smoke", action="store_true", help="Run rapid 2-superbatch smoke test")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and start from SB 1")
    parser.add_argument("--pack-only", nargs=2, metavar=("RAW_QUANT_BIN", "OUT_NNUE"),
                        help="Pack an existing raw Bullet quantised.bin into RSTNNV9 format")
    args = parser.parse_args()

    if args.pack_only:
        raw_path, out_nnue = Path(args.pack_only[0]), Path(args.pack_only[1])
        pack_v9_nnue(raw_path.read_bytes(), out_nnue)
        return 0

    sb = 2 if args.smoke else args.superbatches
    trainer_dir = args.work_dir / "trainer"
    data_dir = args.work_dir / "data"
    ckpt_dir = args.work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_ckpt_dir = (args.drive_dir / "checkpoints") if (args.drive_dir and not args.smoke) else None

    setup_bullet(args.bullet_dir, trainer_dir)
    data_bins = prepare_data(data_dir, args.smoke)

    start_sb = 1
    resume_ckpt = ""
    if not args.smoke and not args.fresh:
        local_latest = find_latest_resumable_ckpt(ckpt_dir)
        drive_latest = find_latest_resumable_ckpt(drive_ckpt_dir) if drive_ckpt_dir else None
        chosen = None
        if local_latest and drive_latest:
            chosen = local_latest if local_latest[0] >= drive_latest[0] else drive_latest
        else:
            chosen = local_latest or drive_latest

        if chosen is not None:
            found_sb, found_path = chosen
            if found_path.parent != ckpt_dir:
                local_copy = ckpt_dir / found_path.name
                if local_copy.exists():
                    shutil.rmtree(local_copy, ignore_errors=True)
                print(f"[RESUME] Restoring '{found_path.name}' from Drive to local SSD...")
                shutil.copytree(found_path, local_copy)
                found_path = local_copy
            start_sb = found_sb + 1
            resume_ckpt = str(found_path)
            print(f"[RESUME] Found checkpoint at SB {found_sb}. Next SB: {start_sb}/{sb}")

    if start_sb <= sb:
        trainer_bin = trainer_dir / "target" / "release" / "rista_v9_trainer"
        train_env = os.environ.copy()
        train_env["START_SUPERBATCH"] = str(start_sb)
        train_env["RESUME_CHECKPOINT"] = resume_ckpt

        stop_sync = threading.Event()
        sync_thread = None
        if drive_ckpt_dir is not None:
            def _backup_loop() -> None:
                while not stop_sync.wait(30.0):
                    try:
                        sync_checkpoints_to_drive(ckpt_dir, drive_ckpt_dir)
                    except Exception as exc:
                        print(f"\n[DRIVE] Sync warning: {exc}", flush=True)

            sync_thread = threading.Thread(target=_backup_loop, daemon=True)
            sync_thread.start()

        try:
            run([str(trainer_bin), str(ckpt_dir), str(sb), *[str(p) for p in data_bins]], env=train_env)
        finally:
            stop_sync.set()
            if sync_thread is not None:
                sync_thread.join(timeout=5.0)
            if drive_ckpt_dir is not None:
                sync_checkpoints_to_drive(ckpt_dir, drive_ckpt_dir)
    else:
        print(f"[RESUME] Checkpoint already reached SB {start_sb - 1} >= {sb}; skipping training.")

    final_raw = ckpt_dir / f"rista_v9-{sb}" / "quantised.bin"
    if not final_raw.exists():
        candidates = sorted(ckpt_dir.rglob("quantised.bin"))
        if not candidates:
            raise FileNotFoundError(f"No quantised.bin found under {ckpt_dir}")
        final_raw = candidates[-1]

    out_nnue = args.work_dir / "rista_v9.nnue"
    pack_v9_nnue(final_raw.read_bytes(), out_nnue)

    if args.drive_dir:
        args.drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_nnue, args.drive_dir / "rista_v9.nnue")
        print(f"[DRIVE] Backed up to {args.drive_dir / 'rista_v9.nnue'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
