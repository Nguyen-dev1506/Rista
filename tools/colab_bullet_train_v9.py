#!/usr/bin/env python3
"""
Rista NNUE V9 (Deep Pairwise) - Colab A100 Rust CUDA Trainer (jw1912/bullet).

Architecture:
  (768*8 -> 512)x2 -> Pairwise CReLU (256+256=512)
  -> L1 (512 -> 16, 8 output buckets, int8 Q=64)
  -> Dual Activation (SCReLU + CReLU -> 32)
  -> L2 (32 -> 32, 8 output buckets, f32 CReLU)
  -> L3 (32 -> 1, 8 output buckets, f32) -> * 189.0 cp

Usage on Google Colab (A100 80GB):
  python tools/colab_bullet_train_v9.py --smoke
  python tools/colab_bullet_train_v9.py --drive-dir /content/drive/MyDrive/Rista_V9
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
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
DEFAULT_NETWORK_SCALE = 189.0

SHARD_URLS = [
    "https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-05-may-16p.min-v2.v6.binpack",
    "https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-06-jun-16p.min-v2.v6.binpack",
    "https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-11-nov-16p.min-v2.v6.binpack",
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
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data_path = args.get(1).expect("Usage: rista_v9_trainer <data.bin> <out_dir> <superbatches>");
    let out_dir = args.get(2).expect("Missing out_dir");
    let superbatches: usize = args
        .get(3)
        .expect("Missing superbatches")
        .parse()
        .expect("Invalid superbatches");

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
            SavedFormat::id("l2w"),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w"),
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

    let schedule = TrainingSchedule {
        net_id: "rista_v9".to_string(),
        eval_scale: 325.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch: 1,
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

    let data_loader = DirectSequentialDataLoader::new(&[data_path.as_str()]);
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


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[CMD] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def setup_bullet(bullet_dir: Path, trainer_dir: Path) -> None:
    if not bullet_dir.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/jw1912/bullet.git", str(bullet_dir)])

    run(["cargo", "build", "--release", "-p", "bullet-utils"], cwd=bullet_dir)

    trainer_dir.mkdir(parents=True, exist_ok=True)
    (trainer_dir / "Cargo.toml").write_text(RUST_CARGO_TOML, encoding="utf-8")
    src_dir = trainer_dir / "src"
    src_dir.mkdir(exist_ok=True)
    (src_dir / "main.rs").write_text(RUST_MAIN_RS, encoding="utf-8")
    run(["cargo", "build", "--release"], cwd=trainer_dir)


def prepare_data(data_dir: Path, bullet_utils_bin: Path, smoke: bool) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    merged_bin = data_dir / ("smoke_test80.bullet" if smoke else "train_test80_bt4.bullet")
    if merged_bin.exists() and merged_bin.stat().st_size > 0:
        print(f"[DATA] Reusing existing {merged_bin}")
        return merged_bin

    urls = SHARD_URLS[:1] if smoke else SHARD_URLS
    converted_parts: list[Path] = []
    for idx, url in enumerate(urls):
        name = Path(url).name
        binpack_path = data_dir / name
        bullet_part = data_dir / f"shard_{idx}.bullet"
        if not binpack_path.exists():
            if smoke:
                # Download first ~128 MB only for rapid smoke validation
                run(["curl", "-L", "-r", "0-134217727", "-o", str(binpack_path), url])
            else:
                run(["curl", "-L", "-o", str(binpack_path), url])

        if not bullet_part.exists():
            run([
                str(bullet_utils_bin),
                "convert",
                "--from", "binpack",
                "--input", str(binpack_path),
                "--output", str(bullet_part),
                "--threads", "8",
                "--strict-filter",
            ])
        converted_parts.append(bullet_part)

    if len(converted_parts) == 1:
        shutil.copy2(converted_parts[0], merged_bin)
    else:
        run([
            str(bullet_utils_bin),
            "interleave",
            *[str(p) for p in converted_parts],
            "--output", str(merged_bin),
        ])
    return merged_bin


def main() -> int:
    parser = argparse.ArgumentParser(description="Rista NNUE V9 Colab A100 Trainer")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/rista_v9_work"))
    parser.add_argument("--bullet-dir", type=Path, default=Path("/content/bullet"))
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--superbatches", type=int, default=250)
    parser.add_argument("--smoke", action="store_true", help="Run rapid 2-superbatch smoke test")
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

    setup_bullet(args.bullet_dir, trainer_dir)
    bullet_utils_bin = args.bullet_dir / "target" / "release" / "bullet-utils"
    data_bin = prepare_data(data_dir, bullet_utils_bin, args.smoke)

    trainer_bin = trainer_dir / "target" / "release" / "rista_v9_trainer"
    run([str(trainer_bin), str(data_bin), str(ckpt_dir), str(sb)])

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
