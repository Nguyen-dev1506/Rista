# %% [markdown]
# # Rista 8.0 NNUE v6 (`V6-B`) Training on Google Colab (T4 / L4 / A100 GPU + jw1912/bullet)
#
# - **Architecture (`V6-B`)**: `(768 * 12 -> 512)x2 -> Pairwise(512) -> 16 (SCReLU+CReLU -> 32) -> 32 -> 8`
#   - `L0` Feature Transformer: `768 * 12 -> 512` (`int16_t`, `QA = 255`), `l0f` factoriser (`768 -> 512`) merged into `l0w`, clamped `[-1.50, 1.50]` (`l0b` clamped `[-3.0, 3.0]`)
#   - `PairwiseMul`: `512 -> 256` per perspective (`512` total `uint8_t` in `[0, 127]`, `S_ft = 255^2 / 512 ~= 127`)
#   - `L1`: `512 -> 16` (`int8_t`, `QB = 32`, clamped `[-3.90, 3.90]`, `i32` bias scale `4,064`, `>> 5`), dual `SCReLU(0..15) + CReLU(16..31) -> 32`
#   - `L2`: `32 -> 32` (`int8_t`, `QB2 = 64`, clamped `[-1.98, 1.98]`, `i32` bias scale `8,128`, `>> 6`)
#   - `L3`: `32 -> 8` (`int8_t`, `QB3 = 64`, clamped `[-1.98, 1.98]`, `i32` bias scale `8,128`, `MaterialCount<8>`)
# - **Binary Format (`"RSTNNUE\0"` 64-byte header + CRC32)**:
#   - Payload: `9,447,904` bytes; Total with 64-byte header: `9,447,968` bytes (`9.01 MiB`, fits `12 MB` L3)
# - **Upgrades over `v5`**:
#   - Fixes `REQUIRED_CKPT_FILES` bug by separating `is_exportable_checkpoint()` vs `is_resumable_checkpoint()`
#   - Pre-run `EVAL_SCALE` calibration on `val.data` + gentle `LinearWDL(0.65 -> 0.85)`
#   - 1-SB linear LR warmup (`1e-4 -> 1e-3`) + `CosineDecayLR(1e-3 -> 2e-5)`
#   - Power loss (`power = 2.5`) option + `85/15` data blend support
#   - Phase-stratified validation (OP / MG / EG) + SWA (`sb170..sb200`) & top-3 checkpoint selection (`sb140/170/200/SWA`)
#
# ## Quick Google Colab Cell Usage
# ```python
# from google.colab import drive
# drive.mount('/content/drive')
# !git clone https://github.com/Nguyen-dev1506/Rista.git /content/Rista
# %cd /content/Rista
#
# # Fast smoke test (~2-3 min):
# !python tools/colab_bullet_train_v6.py --smoke
#
# # Full training (1B positions + 5M val, 200 superbatches, SWA + phase val):
# !python tools/colab_bullet_train_v6.py
# ```

# %%
from __future__ import annotations

import argparse
import array
import math
import os
import random
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

# ==============================================================================
# ARCHITECTURE & QUANTIZATION CONSTANTS (V6-B)
# ==============================================================================
NET_ID = "rista_512_k12_b8"
HEADER_MAGIC = b"RSTNNUE\x00"
HEADER_VERSION = 6
ARCH_FLAG_PAIRWISE_DUAL = 1  # Pairwise(512) -> 16 (SCReLU+CReLU -> 32) -> 32 -> 8
HEADER_BYTES = 64

INPUT_SIZE = 768
NUM_INPUT_BUCKETS = 12
FEATURE_SIZE = INPUT_SIZE * NUM_INPUT_BUCKETS  # 768 * 12 = 9,216
HL_SIZE = 512
PAIRWISE_HALF = HL_SIZE // 2                 # 256 per perspective
PAIRWISE_DIM = HL_SIZE                       # 512 (256 STM + 256 NTM)
L1_OUT = 16
L2_IN = L1_OUT * 2                           # 32 (16 SCReLU + 16 CReLU)
L2_OUT = 32
NUM_OUTPUT_BUCKETS = 8

QA = 255
S_FT = 127                                   # floor(255 * 255 / 512) = 127
QB = 32                                      # L1 weight scale
QB2 = 64                                     # L2 weight scale
QB3 = 64                                     # L3 weight scale
L1B_SCALE = S_FT * QB                        # 127 * 32 = 4,064
L2B_SCALE = S_FT * QB2                       # 127 * 64 = 8,128
L3B_SCALE = S_FT * QB3                       # 127 * 64 = 8,128
CPP_EVAL_SCALE = 100                         # Stored in header for C++ search.cpp parity
DEFAULT_EVAL_SCALE = 180.0                   # Fallback if calibration disabled

# 32 half-board squares (files A-D, ranks 1-8) -> 12 mirrored king input buckets (0..11)
BUCKET_LAYOUT: tuple[int, ...] = (
    0, 1, 2, 3,      # rank 1 (A1/H1, B1/G1, C1/F1, D1/E1)
    4, 4, 5, 5,      # rank 2
    6, 6, 7, 7,      # rank 3
    8, 8, 9, 9,      # rank 4
    10, 10, 10, 10,  # rank 5
    10, 10, 10, 10,  # rank 6
    11, 11, 11, 11,  # rank 7
    11, 11, 11, 11,  # rank 8
)

assert len(BUCKET_LAYOUT) == 32
assert set(BUCKET_LAYOUT) == set(range(NUM_INPUT_BUCKETS))

# Tensor element counts
N_L0W = FEATURE_SIZE * HL_SIZE               # 9,216 * 512 = 4,718,592
N_L0B = HL_SIZE                              # 512
N_L1W = PAIRWISE_DIM * L1_OUT                # 512 * 16 = 8,192
N_L1B = L1_OUT                               # 16
N_L2W = L2_IN * L2_OUT                       # 32 * 32 = 1,024
N_L2B = L2_OUT                               # 32
N_L3W = NUM_OUTPUT_BUCKETS * L2_OUT          # 8 * 32 = 256
N_L3B = NUM_OUTPUT_BUCKETS                   # 8

# Tensor byte sizes
L0W_BYTES = N_L0W * 2                        # 9,437,184 (i16)
L0B_BYTES = N_L0B * 2                        #     1,024 (i16)
L1W_BYTES = N_L1W * 1                        #     8,192 (i8)
L1B_BYTES = N_L1B * 4                        #        64 (i32)
L2W_BYTES = N_L2W * 1                        #     1,024 (i8)
L2B_BYTES = N_L2B * 4                        #       128 (i32)
L3W_BYTES = N_L3W * 1                        #       256 (i8)
L3B_BYTES = N_L3B * 4                        #        32 (i32)

RAW_PAYLOAD_BYTES = (
    L0W_BYTES + L0B_BYTES + L1W_BYTES + L1B_BYTES + L2W_BYTES + L2B_BYTES + L3W_BYTES + L3B_BYTES
)  # 9,447,904 bytes
TOTAL_NNUE_BYTES = HEADER_BYTES + RAW_PAYLOAD_BYTES  # 9,447,968 bytes
BULLET_TAIL_MAGIC = b"bullet" * 8
BULLET_TAIL_BYTES = len(BULLET_TAIL_MAGIC)   # 48 bytes

# 64-byte header struct:
# magic[8], version(u16), arch_flags(u16), k_buckets(u8), out_buckets(u8),
# hidden_size(u16), l1_out(u8), l2_out(u8), qa(u16), qb(u16), eval_scale(u16),
# crc32(u32), payload_bytes(u32), bucket_layout[32]
HEADER_STRUCT = struct.Struct("<8sHHBBHBBHHHII32s")
assert HEADER_STRUCT.size == HEADER_BYTES

# ==============================================================================
# DEFAULT DATASET & SCHEDULE (T4 / L4 / A100)
# ==============================================================================
DEFAULT_POSITIONS = 1_000_000_000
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
DEFAULT_TACTICAL_URLS = [
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-9.bullet.bin.zst",
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-10.bullet.bin.zst",
]
DEFAULT_TACTICAL_BLEND = 0.15  # 85% primary S2 + 15% mixed tactical/endgame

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
DEFAULT_FINAL_LR = 0.00002
DEFAULT_WDL_PROPORTION = 0.75
DEFAULT_WDL_START = 0.65
DEFAULT_WDL_END = 0.85
DEFAULT_LOSS_POWER = 2.5
DEFAULT_SWA_START = 170
DEFAULT_SWA_END = 200
DEFAULT_CPU_THREADS = 4

DEFAULT_WORK_DIR = Path("/content/bullet_train_v6")
DEFAULT_DATA_DIR = Path("/content/data_v6")
DRIVE_MOUNT = Path("/content/drive")
DRIVE_BACKUP_DIR = DRIVE_MOUNT / "MyDrive" / "Rista_NNUE_v6_Checkpoints"

BULLET_RECORD_BYTES = 32
BULLET_RECORD_STRUCT = struct.Struct("<Q16shBBB3s")  # occ, pcs[16], score(i16), result(u8), ksq(u8), opp_ksq(u8), extra(3)
assert BULLET_RECORD_STRUCT.size == BULLET_RECORD_BYTES


def format_bucket_layout_rust() -> str:
    rows = []
    for r in range(8):
        chunk = ", ".join(str(x) for x in BUCKET_LAYOUT[r * 4 : (r + 1) * 4])
        rows.append(f"        {chunk},")
    return "\n".join(rows)


def format_layout_doc() -> str:
    return f"""
Rista 8.0 NNUE v6 (V6-B) Binary Layout ({NET_ID}.nnue)
========================================================
Architecture : ({INPUT_SIZE} * {NUM_INPUT_BUCKETS} -> {HL_SIZE}) x 2 -> Pairwise({PAIRWISE_DIM}) -> {L1_OUT} (SCReLU+CReLU -> {L2_IN}) -> {L2_OUT} -> {NUM_OUTPUT_BUCKETS}
Factoriser   : l0f ({INPUT_SIZE} -> {HL_SIZE}) merged into l0w on export (l0w + l0f), both clamped to [-1.50, 1.50]
Quantization : QA={QA}, S_ft={S_FT}, QB={QB}, QB2={QB2}, QB3={QB3}, C++ EVAL_SCALE={CPP_EVAL_SCALE}
Header       : 64 bytes (magic="RSTNNUE\\0", version={HEADER_VERSION}, arch_flags={ARCH_FLAG_PAIRWISE_DUAL}, CRC32, bucket_layout[32])
Total Size   : {TOTAL_NNUE_BYTES:,} bytes ({TOTAL_NNUE_BYTES / (1024 * 1024):.2f} MiB; payload {RAW_PAYLOAD_BYTES:,} bytes)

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
  0. Header : 64 bytes (offset 0)
  1. l0w    : int16_t[{N_L0W}] = {L0W_BYTES:>9,} bytes (offset {HEADER_BYTES})         [QA={QA}, merged l0w+l0f, [-765, 765]]
  2. l0b    : int16_t[{N_L0B}]     = {L0B_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES}) [QA={QA}, [-765, 765]]
  3. l1w    : int8_t[{N_L1W}]    = {L1W_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES + L0B_BYTES}) [QB={QB}, packed [128][16][4]]
  4. l1b    : int32_t[{N_L1B}]      = {L1B_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES + L0B_BYTES + L1W_BYTES}) [scale={L1B_SCALE}]
  5. l2w    : int8_t[{N_L2W}]    = {L2W_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES + L0B_BYTES + L1W_BYTES + L1B_BYTES}) [QB2={QB2}, packed [8][32][4]]
  6. l2b    : int32_t[{N_L2B}]      = {L2B_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES + L0B_BYTES + L1W_BYTES + L1B_BYTES + L2W_BYTES}) [scale={L2B_SCALE}]
  7. l3w    : int8_t[{N_L3W}]     = {L3W_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES + L0B_BYTES + L1W_BYTES + L1B_BYTES + L2W_BYTES + L2B_BYTES}) [QB3={QB3}, [8][32]]
  8. l3b    : int32_t[{N_L3B}]       = {L3B_BYTES:>9,} bytes (offset {HEADER_BYTES + L0W_BYTES + L0B_BYTES + L1W_BYTES + L1B_BYTES + L2W_BYTES + L2B_BYTES + L3W_BYTES}) [scale={L3B_SCALE}]

C++ AVX2 Inference Chain:
  Pairwise : p = _mm256_mulhi_epi16(_mm256_slli_epi16(clamp(acc_lo,0,255), 7), clamp(acc_hi,0,255)) -> uint8[512]
  L1       : o1 = (dot(x, l1w) + l1b) >> 5; act = clamp(o1, 0, 127); a1 = [SCReLU(act), CReLU(act)]
  L2       : a2 = clamp((dot(a1, l2w) + l2b) >> 6, 0, 127)
  L3       : eval_cp = ((dot(a2, l3w[bucket]) + l3b[bucket]) * {CPP_EVAL_SCALE}) / {L3B_SCALE}
""".strip()


def format_colab_instructions() -> str:
    return f"""
=== Google Colab Cell Instructions (V6-B) ===

Cell 1 — Mount Drive & Clone/Update Repo:
  from google.colab import drive
  drive.mount('/content/drive')
  !git clone https://github.com/Nguyen-dev1506/Rista.git /content/Rista
  %cd /content/Rista

Cell 2 — Fast Smoke Test (verifies CUDA, Rust build, calibration, streaming, and {NET_ID}.nnue export):
  !python tools/colab_bullet_train_v6.py --smoke

Cell 3 — Full Training (1B train w/ 85/15 blend + 5M val, 200 SB, 1-SB Warmup + Cosine LR, SWA sb170..200):
  !python tools/colab_bullet_train_v6.py

Cell 4 — Top-3 + SWA Checkpoint Gauntlet (after training):
  # Compare sb140, sb170, sb200, and SWA with fastchess at tc=8+0.08 passing option.EvalFile=...
""".strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Train Rista 8.0 NNUE V6-B ((768*12->{HL_SIZE})x2->Pairwise->16->32->8) "
            "with jw1912/bullet on Google Colab."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode_group = parser.add_argument_group("Mode & Info")
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke-test mode (1M train + 100K val positions, 2 tiny superbatches).",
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
    mode_group.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline dry-run validation of V6-B header, CRC32, repacking, SWA, and calibration.",
    )

    data_group = parser.add_argument_group("Dataset & Validation")
    data_group.add_argument(
        "--positions",
        type=int,
        default=DEFAULT_POSITIONS,
        help="Total training positions to stream (~1B recommended).",
    )
    data_group.add_argument(
        "--dataset-urls",
        nargs="+",
        default=DEFAULT_DATASET_URLS,
        help="Primary .bullet.bin.zst shard URLs (85%% of blend).",
    )
    data_group.add_argument(
        "--tactical-urls",
        nargs="*",
        default=DEFAULT_TACTICAL_URLS,
        help="Secondary tactical/endgame .bullet.bin.zst shard URLs (15%% of blend; empty disables blend).",
    )
    data_group.add_argument(
        "--tactical-blend",
        type=float,
        default=DEFAULT_TACTICAL_BLEND,
        help="Fraction of training data drawn from --tactical-urls (0.0 disables).",
    )
    data_group.add_argument(
        "--val-positions",
        type=int,
        default=DEFAULT_VAL_POSITIONS,
        help="Validation positions to stream from --val-url (0 disables validation).",
    )
    data_group.add_argument(
        "--val-url",
        default=DEFAULT_VAL_URL,
        help="Disjoint .bullet.bin.zst shard URL for validation.",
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
    sched_group.add_argument("--superbatches", type=int, default=DEFAULT_SUPERBATCHES, help="Total superbatches.")
    sched_group.add_argument("--save-rate", type=int, default=DEFAULT_SAVE_RATE, help="Checkpoint interval (SB).")
    sched_group.add_argument("--lr-scheduler", choices=("cosine", "exponential", "step"), default="cosine")
    sched_group.add_argument("--warmup-sb", type=int, default=1, help="Linear LR warmup superbatches (0 disables).")
    sched_group.add_argument("--initial-lr", type=float, default=DEFAULT_INITIAL_LR, help="Peak LR after warmup.")
    sched_group.add_argument("--final-lr", type=float, default=DEFAULT_FINAL_LR, help="Final LR.")
    sched_group.add_argument("--lr-step-size", type=int, default=20)
    sched_group.add_argument("--lr-gamma", type=float, default=0.3)
    sched_group.add_argument("--wdl-scheduler", choices=("constant", "linear"), default="linear")
    sched_group.add_argument("--wdl-proportion", type=float, default=DEFAULT_WDL_PROPORTION)
    sched_group.add_argument("--wdl-start", type=float, default=DEFAULT_WDL_START)
    sched_group.add_argument("--wdl-end", type=float, default=DEFAULT_WDL_END)
    sched_group.add_argument(
        "--loss-power",
        type=float,
        default=DEFAULT_LOSS_POWER,
        help="Power loss exponent (2.5 recommended; 2.0 uses standard MSE).",
    )
    sched_group.add_argument(
        "--eval-scale",
        default="auto",
        help="Evaluation scale (cp per unit logit) or 'auto' to calibrate on val.data.",
    )
    sched_group.add_argument("--swa-start", type=int, default=DEFAULT_SWA_START, help="First SB for SWA averaging.")
    sched_group.add_argument("--swa-end", type=int, default=DEFAULT_SWA_END, help="Last SB for SWA averaging.")
    sched_group.add_argument("--threads", type=int, default=DEFAULT_CPU_THREADS, help="CPU dataloader threads.")

    path_group = parser.add_argument_group("Paths & Persistence")
    path_group.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    path_group.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    path_group.add_argument(
        "--output-nnue",
        type=Path,
        default=None,
        help=f"Output path for final quantized .nnue file (default: <work-dir>/{NET_ID}.nnue).",
    )
    path_group.add_argument("--no-drive", action="store_true", help="Disable Google Drive mounting and backup.")
    path_group.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and start from SB 1.")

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
        args.warmup_sb = 1
        args.swa_start = 1
        args.swa_end = 2

    if args.positions < len(args.dataset_urls):
        parser.error(f"--positions ({args.positions}) must be >= number of dataset URLs ({len(args.dataset_urls)})")
    if not (0.0 <= args.tactical_blend < 1.0):
        parser.error("--tactical-blend must be in [0.0, 1.0)")
    if args.val_positions < 0:
        parser.error("--val-positions must be >= 0")
    if args.val_freq <= 0 or args.batch_size <= 0 or args.batches_per_superbatch <= 0:
        parser.error("--val-freq, --batch-size, and --batches-per-superbatch must be positive")
    if args.superbatches <= 0 or args.save_rate <= 0 or args.threads <= 0:
        parser.error("--superbatches, --save-rate, and --threads must be positive")
    if args.initial_lr <= 0 or args.final_lr <= 0:
        parser.error("Learning rates must be positive")
    if args.loss_power < 1.0:
        parser.error("--loss-power must be >= 1.0")
    if args.eval_scale != "auto":
        try:
            val = float(args.eval_scale)
            if val <= 0:
                raise ValueError
            args.eval_scale = val
        except ValueError:
            parser.error("--eval-scale must be 'auto' or a positive float")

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


def _prepend_env_path(env: dict, key: str, entries: list[str]) -> None:
    existing = [p for p in env.get(key, "").split(os.pathsep) if p]
    merged: list[str] = []
    for p in entries + existing:
        if p and p not in merged:
            merged.append(p)
    env[key] = os.pathsep.join(merged)


def setup_cuda_env() -> dict:
    env = os.environ.copy()
    run("nvidia-smi", env=env)

    cuda_path = env.get("CUDA_PATH", "")
    if not cuda_path or not (Path(cuda_path) / "bin" / "nvcc").exists():
        candidates = [Path("/usr/local/cuda")] + sorted(Path("/usr/local").glob("cuda-*"), reverse=True)
        for cand in candidates:
            if cand.exists() and (cand / "include").exists() and (cand / "bin" / "nvcc").exists():
                cuda_path = str(cand)
                break
        if not cuda_path or not Path(cuda_path).exists():
            for cand in candidates:
                if cand.exists() and (cand / "include").exists():
                    cuda_path = str(cand)
                    break
    if not cuda_path or not Path(cuda_path).exists():
        raise RuntimeError("Could not locate CUDA installation (CUDA_PATH). Make sure Colab GPU runtime is enabled.")

    env["CUDA_PATH"] = cuda_path
    _prepend_env_path(env, "PATH", [f"{cuda_path}/bin"])
    _prepend_env_path(env, "LD_LIBRARY_PATH", [f"{cuda_path}/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu"])

    nvcc_bin = shutil.which("nvcc", path=env.get("PATH"))
    if nvcc_bin is None:
        raise RuntimeError(f"nvcc not found in PATH or {cuda_path}/bin. CUDA toolkit is incomplete.")
    print(f"[CUDA] CUDA_PATH={env['CUDA_PATH']}, nvcc={nvcc_bin}")
    return env


def _get_rustc_version(env: dict) -> tuple[int, int] | None:
    try:
        res = subprocess.run(
            ["rustc", "--version"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        out = res.stdout.strip()
        print(f"[Rust] Found {out}")
        m = re.search(r"rustc (\d+)\.(\d+)", out)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def _has_working_cargo(env: dict) -> bool:
    try:
        subprocess.run(
            ["cargo", "--version"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return False


def install_deps(env: dict) -> dict:
    missing_pkgs = [pkg for pkg in ("zstd", "curl", "git") if shutil.which(pkg, path=env.get("PATH")) is None]
    if shutil.which("cc", path=env.get("PATH")) is None and shutil.which("gcc", path=env.get("PATH")) is None:
        missing_pkgs.append("build-essential")
    if missing_pkgs:
        print(f"[Deps] Installing missing packages: {', '.join(missing_pkgs)}...")
        run(f"apt-get update -qq && apt-get install -y -qq {' '.join(missing_pkgs)}", env=env)

    cargo_bin = Path.home() / ".cargo" / "bin"
    _prepend_env_path(env, "PATH", [str(cargo_bin)])

    ver = _get_rustc_version(env)
    has_cargo = _has_working_cargo(env)

    if ver is None or not has_cargo:
        if shutil.which("rustup", path=env.get("PATH")) is not None:
            print("[Rust] rustup found without active default toolchain; installing & activating stable...")
            run("rustup toolchain install stable && rustup default stable", env=env)
        else:
            print("[Rust] Installing rustup (stable)...")
            run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable", env=env)
        ver = _get_rustc_version(env)
        has_cargo = _has_working_cargo(env)

    if ver is None or not has_cargo:
        raise RuntimeError("Rust toolchain setup failed: rustc or cargo is still unavailable.")

    if ver < (1, 87):
        print("[Rust] Version < 1.87, updating via rustup...")
        if shutil.which("rustup", path=env.get("PATH")) is not None:
            run("rustup update stable && rustup default stable", env=env)
        else:
            run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable", env=env)

    run("rustc --version && cargo --version", env=env)
    return env


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def calibrate_eval_scale(val_path: Path, max_samples: int = 200_000) -> float:
    """Solve S* = argmin_S MSE(wdl, sigmoid(cp / S)) on Bullet 32-byte records."""
    total_bytes = val_path.stat().st_size
    total_records = total_bytes // BULLET_RECORD_BYTES
    if total_records == 0:
        raise RuntimeError(f"Validation file is empty: {val_path}")

    stride = max(1, total_records // max_samples)
    samples: list[tuple[float, float]] = []
    with open(val_path, "rb") as f:
        idx = 0
        while len(samples) < max_samples:
            chunk = f.read(BULLET_RECORD_BYTES * 4096)
            if not chunk:
                break
            n_rec = len(chunk) // BULLET_RECORD_BYTES
            for i in range(n_rec):
                if (idx % stride) == 0:
                    _, _, score_cp, res_byte, _, _, _ = BULLET_RECORD_STRUCT.unpack_from(
                        chunk, i * BULLET_RECORD_BYTES
                    )
                    wdl = 0.5 * res_byte if res_byte <= 2 else 0.5
                    samples.append((float(score_cp), wdl))
                    if len(samples) >= max_samples:
                        break
                idx += 1

    def mse_for_scale(s: float) -> float:
        inv_s = 1.0 / s
        acc = 0.0
        for cp, wdl in samples:
            diff = _sigmoid(cp * inv_s) - wdl
            acc += diff * diff
        return acc / len(samples)

    # Golden-section search on [80.0, 600.0]
    lo, hi = 80.0, 600.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = mse_for_scale(c), mse_for_scale(d)
    for _ in range(28):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = mse_for_scale(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = mse_for_scale(d)

    best_s = 0.5 * (lo + hi)
    best_mse = mse_for_scale(best_s)
    print(f"[Calibrate] Solved EVAL_SCALE S* = {best_s:.2f} cp/logit (MSE={best_mse:.6f} on {len(samples):,} pos)")
    return round(best_s, 2)


def analyze_val_phases(val_path: Path, max_samples: int = 100_000) -> dict[str, int]:
    """Count Opening (>=26 pcs), Middlegame (14..25 pcs), Endgame (<=13 pcs) in val.data."""
    counts = {"OP": 0, "MG": 0, "EG": 0}
    total_records = val_path.stat().st_size // BULLET_RECORD_BYTES
    stride = max(1, total_records // max_samples)
    seen = 0
    with open(val_path, "rb") as f:
        idx = 0
        while seen < max_samples:
            chunk = f.read(BULLET_RECORD_BYTES * 4096)
            if not chunk:
                break
            n_rec = len(chunk) // BULLET_RECORD_BYTES
            for i in range(n_rec):
                if (idx % stride) == 0:
                    occ, = struct.unpack_from("<Q", chunk, i * BULLET_RECORD_BYTES)
                    pc_cnt = occ.bit_count()
                    if pc_cnt >= 26:
                        counts["OP"] += 1
                    elif pc_cnt >= 14:
                        counts["MG"] += 1
                    else:
                        counts["EG"] += 1
                    seen += 1
                    if seen >= max_samples:
                        break
                idx += 1
    print(f"[ValPhases] Sampled {seen:,} positions -> OP={counts['OP']:,}, MG={counts['MG']:,}, EG={counts['EG']:,}")
    return counts


def build_lr_scheduler_rust(args: argparse.Namespace) -> str:
    if args.lr_scheduler == "cosine":
        base = f"""lr::CosineDecayLR {{
            initial_lr: {args.initial_lr}f32,
            final_lr: {args.final_lr}f32,
            final_superbatch: end_superbatch,
        }}"""
    elif args.lr_scheduler == "exponential":
        base = f"""lr::ExponentialDecayLR {{
            initial_lr: {args.initial_lr}f32,
            final_lr: {args.final_lr}f32,
            final_superbatch: end_superbatch,
        }}"""
    else:
        base = f"""lr::StepLR {{
            start: {args.initial_lr}f32,
            gamma: {args.lr_gamma}f32,
            step: {args.lr_step_size},
        }}"""

    if args.warmup_sb > 0:
        warmup_batches = args.warmup_sb * args.batches_per_superbatch
        return f"""lr::Warmup {{
            inner: {base},
            warmup_batches: {warmup_batches},
        }}"""
    return base


def build_wdl_scheduler_rust(args: argparse.Namespace) -> str:
    if args.wdl_scheduler == "linear":
        return f"wdl::LinearWDL {{ start: {args.wdl_start}f32, end: {args.wdl_end}f32 }}"
    return f"wdl::ConstantWDL {{ value: {args.wdl_proportion}f32 }}"


def generate_main_rs(args: argparse.Namespace, eval_scale: float) -> str:
    lr_expr = build_lr_scheduler_rust(args)
    wdl_expr = build_wdl_scheduler_rust(args)
    net_id = getattr(args, "net_id", NET_ID)
    bucket_rows = format_bucket_layout_rust()

    if abs(args.loss_power - 2.0) < 1e-6:
        loss_expr = "output.sigmoid().squared_error(target)"
    else:
        loss_expr = f"output.sigmoid().power_error(target, {args.loss_power}f32)"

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
const L1_OUT: usize = {L1_OUT};
const L2_IN: usize = {L2_IN};
const L2_OUT: usize = {L2_OUT};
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
            SavedFormat::id("l0w")
                .transform(|store, weights| {{
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                }})
                .round()
                .quantise::<i16>({QA}),
            SavedFormat::id("l0b").round().quantise::<i16>({QA}),
            SavedFormat::id("l1w").round().quantise::<i8>({QB}),
            SavedFormat::id("l1b").round().quantise::<i32>({L1B_SCALE}),
            SavedFormat::id("l2w").round().quantise::<i8>({QB2}),
            SavedFormat::id("l2b").round().quantise::<i32>({L2B_SCALE}),
            SavedFormat::id("l3w").round().quantise::<i8>({QB3}).transpose(),
            SavedFormat::id("l3b").round().quantise::<i32>({L3B_SCALE}),
        ])
        .loss_fn(|output, target| {loss_expr})
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {{
            let l0f = builder.new_weights("l0f", Shape::new(HL_SIZE, {INPUT_SIZE}), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(NUM_INPUT_BUCKETS);

            let mut l0 = builder.new_affine("l0", {INPUT_SIZE} * NUM_INPUT_BUCKETS, HL_SIZE);
            l0.weights = l0.weights + expanded_factoriser;

            let l1 = builder.new_affine("l1", HL_SIZE, L1_OUT);
            let l2 = builder.new_affine("l2", L2_IN, L2_OUT);
            let l3 = builder.new_affine("l3", L2_OUT, NUM_OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).crelu().pairwise_mul();
            let ntm_hidden = l0.forward(ntm_inputs).crelu().pairwise_mul();
            let hidden = stm_hidden.concat(ntm_hidden);

            let o1 = l1.forward(hidden);
            let a1 = o1.screlu().concat(o1.crelu());
            let a2 = l2.forward(a1).crelu();
            l3.forward(a2).select(output_buckets)
        }});

    let l0_clamped = AdamWParams {{ min_weight: -1.50, max_weight: 1.50, ..Default::default() }};
    let l0b_clamped = AdamWParams {{ min_weight: -3.00, max_weight: 3.00, ..Default::default() }};
    let l1_clamped = AdamWParams {{ min_weight: -3.90, max_weight: 3.90, ..Default::default() }};
    let dense_clamped = AdamWParams {{ min_weight: -1.98, max_weight: 1.98, ..Default::default() }};

    trainer.optimiser.set_params_for_weight("l0w", l0_clamped);
    trainer.optimiser.set_params_for_weight("l0f", l0_clamped);
    trainer.optimiser.set_params_for_weight("l0b", l0b_clamped);
    trainer.optimiser.set_params_for_weight("l1w", l1_clamped);
    trainer.optimiser.set_params_for_weight("l2w", dense_clamped);
    trainer.optimiser.set_params_for_weight("l3w", dense_clamped);

    if let Ok(ckpt_path) = std::env::var("RESUME_CHECKPOINT") {{
        if !ckpt_path.is_empty() {{
            let opt_subdir = format!("{{ckpt_path}}/optimiser_state");
            let load_dir = if std::path::Path::new(&opt_subdir).join("weights.bin").exists() {{
                opt_subdir
            }} else {{
                ckpt_path.clone()
            }};
            println!("Resuming optimiser & weights from checkpoint: {{load_dir}}");
            trainer
                .optimiser
                .load_from_checkpoint(&load_dir)
                .expect("Failed to load checkpoint");
        }}
    }}

    let schedule = TrainingSchedule {{
        net_id: "{net_id}".to_string(),
        eval_scale: {eval_scale}f32,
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


def setup_bullet_trainer(env: dict, args: argparse.Namespace, eval_scale: float) -> Path:
    work_dir: Path = args.work_dir
    bullet_dir = work_dir / "bullet"
    trainer_dir = work_dir / "train_rista_v6"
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
name = "train_rista_v6"
version = "0.1.0"
edition = "2024"

[dependencies]
bullet_lib = {{ path = "{bullet_dir}/crates/bullet_lib", features = ["cuda"] }}
"""
    (trainer_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (trainer_dir / "src" / "main.rs").write_text(generate_main_rs(args, eval_scale), encoding="utf-8")

    print("[Build] Compiling train_rista_v6 (--release, CUDA)...")
    run(f"cd '{trainer_dir}' && cargo build --release", env=env)
    binary = trainer_dir / "target" / "release" / "train_rista_v6"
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
    positions_per_shard = total_positions // len(urls)
    target_bytes_total = positions_per_shard * len(urls) * BULLET_RECORD_BYTES

    if out_file.exists() and out_file.stat().st_size == target_bytes_total:
        print(f"[{label}] Reusing existing dataset ({out_file.stat().st_size / 1e9:.2f} GB): {out_file}")
        return out_file

    tmp_file = out_file.with_suffix(".data.tmp")
    if tmp_file.exists():
        tmp_file.unlink()

    bytes_per_shard = positions_per_shard * BULLET_RECORD_BYTES
    print(
        f"[{label}] Streaming {positions_per_shard * len(urls):,} positions "
        f"({target_bytes_total / 1e9:.2f} GB) across {len(urls)} shard(s)..."
    )

    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_retries = 3
    max_workers = min(4, len(urls))
    print_lock = threading.Lock()
    part_files = [out_file.parent / f"{out_file.stem}_shard_{idx}.data" for idx in range(1, len(urls) + 1)]

    def _download_shard(idx: int, url: str, part_file: Path) -> None:
        part_tmp = part_file.with_name(part_file.name + ".tmp")
        part_tmp.unlink(missing_ok=True)
        if part_file.exists() and part_file.stat().st_size == bytes_per_shard:
            with print_lock:
                print(f"[{label}] Shard {idx}/{len(urls)} already complete ({bytes_per_shard / 1e9:.2f} GB).", flush=True)
            return

        with print_lock:
            print(f"[{label}] Shard {idx}/{len(urls)} starting: {url}", flush=True)

        for attempt in range(1, max_retries + 1):
            part_file.unlink(missing_ok=True)
            part_tmp.unlink(missing_ok=True)

            # Note: do NOT enable `set -o pipefail` here because `head -c` closes the pipe early
            # with SIGPIPE (exit 141) once `bytes_per_shard` is reached; `actual == bytes_per_shard`
            # is the exact completeness check.
            cmd = (
                f"curl -fSL --connect-timeout 20 --speed-limit 65536 --speed-time 30 "
                f"--retry 3 --retry-delay 5 {shlex.quote(url)} | zstd -dc | head -c {bytes_per_shard} > {shlex.quote(str(part_tmp))}"
            )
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
                if time.time() - last_report >= 10.0 and part_tmp.exists():
                    written = part_tmp.stat().st_size
                    pct = (written / bytes_per_shard) * 100.0
                    with print_lock:
                        print(
                            f"  [{label}] Shard {idx}/{len(urls)}: {written / 1e9:.2f} / {bytes_per_shard / 1e9:.2f} GB ({pct:.1f}%)",
                            flush=True,
                        )
                    last_report = time.time()

            _, stderr_out = proc.communicate()
            actual = part_tmp.stat().st_size if part_tmp.exists() else 0
            if actual == bytes_per_shard:
                part_tmp.replace(part_file)
                with print_lock:
                    print(f"  [{label}] Shard {idx}/{len(urls)} done ({actual / 1e9:.2f} GB).", flush=True)
                return

            part_tmp.unlink(missing_ok=True)
            with print_lock:
                print(
                    f"  [{label}] Shard {idx} attempt {attempt}/{max_retries} incomplete "
                    f"(got {actual:,} / {bytes_per_shard:,} bytes). "
                    f"stderr: {(stderr_out or '').strip()[:300]}",
                    flush=True,
                )
            if attempt == max_retries:
                raise RuntimeError(
                    f"{label} shard {idx} failed after {max_retries} attempts: got {actual} bytes, expected {bytes_per_shard}"
                )
            time.sleep(3.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_shard, idx, url, pf) for idx, (url, pf) in enumerate(zip(urls, part_files), start=1)]
        for fut in as_completed(futures):
            fut.result()

    if len(part_files) == 1:
        part_files[0].replace(out_file)
    else:
        for pf in part_files:
            with open(tmp_file, "ab") as dst, open(pf, "rb") as src:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            pf.unlink()
        tmp_file.replace(out_file)

    print(f"[{label}] Dataset ready: {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
    return out_file


def interleave_blended_dataset(
    primary_file: Path,
    tactical_file: Path,
    out_file: Path,
    tactical_blend: float,
) -> Path:
    """Interleave primary (1 - tactical_blend) and tactical (tactical_blend) in 32-byte record chunks."""
    expected_size = primary_file.stat().st_size + tactical_file.stat().st_size
    if out_file.exists() and out_file.stat().st_size == expected_size:
        print(f"[Blend] Reusing blended dataset: {out_file}")
        primary_file.unlink(missing_ok=True)
        tactical_file.unlink(missing_ok=True)
        return out_file

    # Block ratio in 1,000-record groups (e.g., 850 primary + 150 tactical = 32 KB, 16x finer than 16,384 batch)
    tac_n = min(99, max(1, round(100 * tactical_blend)))
    pri_n = 100 - tac_n
    pri_chunk = pri_n * 10 * BULLET_RECORD_BYTES
    tac_chunk = tac_n * 10 * BULLET_RECORD_BYTES
    tmp_out = out_file.with_name(out_file.name + ".blend.tmp")
    if tmp_out.exists():
        tmp_out.unlink()

    print(f"[Blend] Interleaving {pri_n}% primary + {tac_n}% tactical -> {out_file}...")
    with open(primary_file, "rb") as fp, open(tactical_file, "rb") as ft, open(tmp_out, "wb") as fout:
        while True:
            b_pri = fp.read(pri_chunk)
            b_tac = ft.read(tac_chunk)
            if not b_pri and not b_tac:
                break
            if b_pri:
                fout.write(b_pri)
            if b_tac:
                fout.write(b_tac)

    tmp_out.replace(out_file)
    primary_file.unlink(missing_ok=True)
    tactical_file.unlink(missing_ok=True)
    print(f"[Blend] Blended dataset ready: {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
    return out_file


def _check_disk_space(data_dir: Path, required_bytes: int, label: str) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(data_dir).free
    print(f"[Disk] Free space in {data_dir}: {free_bytes / 1e9:.1f} GB (peak needed ~{required_bytes / 1e9:.1f} GB for {label})")
    if free_bytes < required_bytes:
        print(
            f"[Disk] WARNING: Low disk space ({free_bytes / 1e9:.1f} GB free < {required_bytes / 1e9:.1f} GB peak). "
            "Training may fail with ENOSPC during blend/streaming unless --positions is reduced or --tactical-blend 0 is used."
        )


def download_datasets(env: dict, args: argparse.Namespace) -> tuple[Path, Path | None]:
    data_dir: Path = args.data_dir
    train_path = data_dir / "train.data"
    val_bytes = args.val_positions * BULLET_RECORD_BYTES

    if args.tactical_urls and args.tactical_blend > 0.0:
        tac_pos = max(len(args.tactical_urls), int(round(args.positions * args.tactical_blend)))
        pri_pos = max(len(args.dataset_urls), args.positions - tac_pos)
        expected_total = (
            (pri_pos // len(args.dataset_urls)) * len(args.dataset_urls)
            + (tac_pos // len(args.tactical_urls)) * len(args.tactical_urls)
        ) * BULLET_RECORD_BYTES

        if train_path.exists() and train_path.stat().st_size == expected_total:
            print(f"[TrainData] Reusing existing blended dataset ({train_path.stat().st_size / 1e9:.2f} GB): {train_path}")
            for leftover in ("train_primary.data", "train_tactical.data", "train.data.blend.tmp", "train.blend.tmp"):
                (data_dir / leftover).unlink(missing_ok=True)
        else:
            # Peak during blend: primary + tactical + train.data.blend.tmp (~2x expected_total) + val
            _check_disk_space(data_dir, expected_total * 2 + val_bytes, "blended train + val")
            pri_file = stream_shards(env, data_dir / "train_primary.data", args.dataset_urls, pri_pos, "PrimaryData")
            tac_file = stream_shards(env, data_dir / "train_tactical.data", args.tactical_urls, tac_pos, "TacticalData")
            train_path = interleave_blended_dataset(pri_file, tac_file, train_path, args.tactical_blend)
    else:
        expected_total = (args.positions // len(args.dataset_urls)) * len(args.dataset_urls) * BULLET_RECORD_BYTES
        if not (train_path.exists() and train_path.stat().st_size == expected_total):
            _check_disk_space(data_dir, int(expected_total * 1.15) + val_bytes, "train + val")
        train_path = stream_shards(env, train_path, args.dataset_urls, args.positions, "TrainData")

    val_path: Path | None = None
    if args.val_positions > 0:
        val_path = stream_shards(env, data_dir / "val.data", [args.val_url], args.val_positions, "ValData")
    else:
        print("[ValData] Validation test_set disabled (--val-positions 0).")

    return train_path, val_path


# ==============================================================================
# CHECKPOINT DETECTION (FIXES v5 REQUIRED_CKPT_FILES BUG)
# ==============================================================================
def _valid_quantised_size(size: int) -> bool:
    if size in (RAW_PAYLOAD_BYTES, RAW_PAYLOAD_BYTES + BULLET_TAIL_BYTES):
        return True
    pad = size - RAW_PAYLOAD_BYTES
    return 0 <= pad <= 64 and (size % 64 == 0)


def is_exportable_checkpoint(ckpt_dir: Path) -> bool:
    """True if checkpoint has a valid quantised.bin ready for .nnue export."""
    q = ckpt_dir / "quantised.bin"
    return q.is_file() and _valid_quantised_size(q.stat().st_size)


def _has_complete_opt_files(opt_dir: Path) -> bool:
    for fname in ("weights.bin", "momentum.bin", "velocity.bin"):
        p = opt_dir / fname
        if not p.is_file() or p.stat().st_size == 0:
            return False
    return True


def is_resumable_checkpoint(ckpt_dir: Path) -> bool:
    """True if checkpoint has weights and complete optimizer state (supports optimiser_state/ subdir)."""
    if not ckpt_dir.is_dir():
        return False
    opt_state = ckpt_dir / "optimiser_state"
    if opt_state.is_dir() and _has_complete_opt_files(opt_state):
        return True
    if _has_complete_opt_files(ckpt_dir):
        return True
    raw_w = ckpt_dir / "raw.bin"
    legacy_w = ckpt_dir / "weights.bin"
    has_weights = (raw_w.is_file() and raw_w.stat().st_size > 0) or (
        legacy_w.is_file() and legacy_w.stat().st_size > 0
    )
    if not has_weights:
        return False
    if opt_state.is_file() and opt_state.stat().st_size > 0:
        return True
    adamw = ckpt_dir / "adamw.bin"
    return adamw.is_file() and adamw.stat().st_size > 0


def find_checkpoints(search_dir: Path, net_id: str = NET_ID, require_resumable: bool = False) -> list[tuple[int, Path]]:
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
        ok = is_resumable_checkpoint(entry) if require_resumable else is_exportable_checkpoint(entry)
        if ok:
            found.append((int(m.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def find_latest_checkpoint(
    search_dir: Path, net_id: str = NET_ID, require_resumable: bool = False
) -> tuple[int, Path] | None:
    found = find_checkpoints(search_dir, net_id=net_id, require_resumable=require_resumable)
    return found[-1] if found else None


# ==============================================================================
# V6-B QUANTIZED PACKING, HEADER + CRC32, SWA & VERIFICATION
# ==============================================================================
def repack_in_out_to_4byte_nnz(raw_bytes: bytes, in_dim: int, out_dim: int) -> bytes:
    """Repack [in_dim][out_dim] int8_t into [in_dim / 4][out_dim][4] for AVX2 4-byte nnz sparse/dense kernels."""
    assert in_dim % 4 == 0
    assert len(raw_bytes) == in_dim * out_dim
    out = bytearray(len(raw_bytes))
    chunks = in_dim // 4
    for c in range(chunks):
        base_in = c * 4
        for j in range(out_dim):
            dst = (c * out_dim + j) * 4
            out[dst + 0] = raw_bytes[(base_in + 0) * out_dim + j]
            out[dst + 1] = raw_bytes[(base_in + 1) * out_dim + j]
            out[dst + 2] = raw_bytes[(base_in + 2) * out_dim + j]
            out[dst + 3] = raw_bytes[(base_in + 3) * out_dim + j]
    return bytes(out)


def build_v6_header(payload: bytes, arch_flags: int = ARCH_FLAG_PAIRWISE_DUAL) -> bytes:
    assert len(payload) == RAW_PAYLOAD_BYTES
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return HEADER_STRUCT.pack(
        HEADER_MAGIC,
        HEADER_VERSION,
        arch_flags,
        NUM_INPUT_BUCKETS,
        NUM_OUTPUT_BUCKETS,
        HL_SIZE,
        L1_OUT,
        L2_OUT,
        QA,
        QB,
        CPP_EVAL_SCALE,
        crc,
        RAW_PAYLOAD_BYTES,
        bytes(BUCKET_LAYOUT),
    )


def parse_and_verify_v6_nnue(nnue_path: Path) -> dict[str, tuple[int, int]]:
    """Verify 64-byte RSTNNUE header, CRC32, and all V6-B tensor bounds."""
    data = nnue_path.read_bytes()
    if len(data) != TOTAL_NNUE_BYTES:
        raise RuntimeError(f"Expected {TOTAL_NNUE_BYTES:,} bytes in {nnue_path}, got {len(data):,}")

    (
        magic, version, _arch_flags, k_buckets, out_buckets,
        hl_size, l1_out, l2_out, qa, qb, eval_scale,
        expected_crc, payload_bytes, layout_bytes,
    ) = HEADER_STRUCT.unpack_from(data, 0)

    if magic != HEADER_MAGIC or version != HEADER_VERSION:
        raise RuntimeError(f"Invalid header magic/version in {nnue_path}: {magic!r} v{version}")
    if (k_buckets, out_buckets, hl_size, l1_out, l2_out, qa, qb, eval_scale, payload_bytes) != (
        NUM_INPUT_BUCKETS, NUM_OUTPUT_BUCKETS, HL_SIZE, L1_OUT, L2_OUT, QA, QB, CPP_EVAL_SCALE, RAW_PAYLOAD_BYTES
    ):
        raise RuntimeError(f"Header metadata mismatch in {nnue_path}")
    if tuple(layout_bytes) != BUCKET_LAYOUT:
        raise RuntimeError(f"Bucket layout mismatch in {nnue_path}")

    payload = data[HEADER_BYTES:]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise RuntimeError(f"CRC32 mismatch in {nnue_path}: expected {expected_crc:#010x}, got {actual_crc:#010x}")

    return _verify_payload_bounds(payload, nnue_path)


def _verify_payload_bounds(payload: bytes, label: Path | str) -> dict[str, tuple[int, int]]:
    if len(payload) != RAW_PAYLOAD_BYTES:
        raise RuntimeError(f"Invalid payload size for {label}: {len(payload):,} != {RAW_PAYLOAD_BYTES:,}")

    off = 0
    l0w = array.array("h")
    l0w.frombytes(payload[off : off + L0W_BYTES])
    off += L0W_BYTES

    l0b = array.array("h")
    l0b.frombytes(payload[off : off + L0B_BYTES])
    off += L0B_BYTES

    l1w = array.array("b")
    l1w.frombytes(payload[off : off + L1W_BYTES])
    off += L1W_BYTES

    l1b = array.array("i")
    l1b.frombytes(payload[off : off + L1B_BYTES])
    off += L1B_BYTES

    l2w = array.array("b")
    l2w.frombytes(payload[off : off + L2W_BYTES])
    off += L2W_BYTES

    l2b = array.array("i")
    l2b.frombytes(payload[off : off + L2B_BYTES])
    off += L2B_BYTES

    l3w = array.array("b")
    l3w.frombytes(payload[off : off + L3W_BYTES])
    off += L3W_BYTES

    l3b = array.array("i")
    l3b.frombytes(payload[off : off + L3B_BYTES])
    off += L3B_BYTES

    if sys.byteorder != "little":
        for arr in (l0w, l0b, l1b, l2b, l3b):
            arr.byteswap()

    stats = {
        "l0w": (min(l0w), max(l0w)),
        "l0b": (min(l0b), max(l0b)),
        "l1w": (min(l1w), max(l1w)),
        "l1b": (min(l1b), max(l1b)),
        "l2w": (min(l2w), max(l2w)),
        "l2b": (min(l2b), max(l2b)),
        "l3w": (min(l3w), max(l3w)),
        "l3b": (min(l3b), max(l3b)),
    }

    if stats["l0w"] == (0, 0) or stats["l1w"] == (0, 0) or stats["l2w"] == (0, 0) or stats["l3w"] == (0, 0):
        raise RuntimeError(f"Zeroed weights in {label}: {stats}")

    max_l0_q = round(3.00 * QA) + 2  # 767
    if stats["l0w"][0] < -max_l0_q or stats["l0w"][1] > max_l0_q:
        raise RuntimeError(f"l0w out of [-{max_l0_q}, {max_l0_q}]: {stats['l0w']}")
    if stats["l0b"][0] < -max_l0_q or stats["l0b"][1] > max_l0_q:
        raise RuntimeError(f"l0b out of [-{max_l0_q}, {max_l0_q}]: {stats['l0b']}")
    if stats["l1w"][0] < -127 or stats["l1w"][1] > 127:
        raise RuntimeError(f"l1w out of [-127, 127]: {stats['l1w']}")

    return stats


def write_clean_nnue(src_quantised_bin: Path, dst_nnue: Path) -> dict[str, tuple[int, int]]:
    """Verify Bullet quantised.bin, repack l1w/l2w for AVX2, prepend 64B header + CRC32."""
    raw = src_quantised_bin.read_bytes()
    if len(raw) == RAW_PAYLOAD_BYTES + BULLET_TAIL_BYTES:
        if raw[RAW_PAYLOAD_BYTES:] != BULLET_TAIL_MAGIC:
            raise RuntimeError(f"Unexpected tail padding in {src_quantised_bin}")
        raw = raw[:RAW_PAYLOAD_BYTES]
    elif _valid_quantised_size(len(raw)) and len(raw) > RAW_PAYLOAD_BYTES:
        tail = raw[RAW_PAYLOAD_BYTES:]
        if not (all(b == 0 for b in tail) or BULLET_TAIL_MAGIC.startswith(tail)):
            raise RuntimeError(f"Unexpected tail padding ({len(tail)}B) in {src_quantised_bin}")
        raw = raw[:RAW_PAYLOAD_BYTES]
    elif len(raw) != RAW_PAYLOAD_BYTES:
        raise RuntimeError(
            f"Unexpected quantised.bin size at {src_quantised_bin}: {len(raw):,} (expected {RAW_PAYLOAD_BYTES:,})"
        )

    # Repack l1w [512][16] -> [128][16][4] and l2w [32][32] -> [8][32][4]
    off_l1w = L0W_BYTES + L0B_BYTES
    off_l1b = off_l1w + L1W_BYTES
    off_l2w = off_l1b + L1B_BYTES
    off_l2b = off_l2w + L2W_BYTES

    repacked_l1w = repack_in_out_to_4byte_nnz(raw[off_l1w:off_l1b], PAIRWISE_DIM, L1_OUT)
    repacked_l2w = repack_in_out_to_4byte_nnz(raw[off_l2w:off_l2b], L2_IN, L2_OUT)

    payload = (
        raw[:off_l1w]
        + repacked_l1w
        + raw[off_l1b:off_l2w]
        + repacked_l2w
        + raw[off_l2b:]
    )
    stats = _verify_payload_bounds(payload, src_quantised_bin)
    header = build_v6_header(payload)

    dst_nnue.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_nnue.with_name(dst_nnue.name + ".tmp")
    tmp_dst.write_bytes(header + payload)
    tmp_dst.replace(dst_nnue)
    return stats


def average_swa_nnues(nnue_paths: list[Path], dst_nnue: Path) -> dict[str, tuple[int, int]]:
    """Stochastic Weight Averaging (SWA) across already-exported V6-B .nnue files."""
    if not nnue_paths:
        raise RuntimeError("No .nnue files provided for SWA.")
    n = len(nnue_paths)
    specs = [
        ("h", N_L0W, L0W_BYTES),
        ("h", N_L0B, L0B_BYTES),
        ("b", N_L1W, L1W_BYTES),
        ("i", N_L1B, L1B_BYTES),
        ("b", N_L2W, L2W_BYTES),
        ("i", N_L2B, L2B_BYTES),
        ("b", N_L3W, L3W_BYTES),
        ("i", N_L3B, L3B_BYTES),
    ]
    accum = [[0] * count for _, count, _ in specs]

    for p in nnue_paths:
        parse_and_verify_v6_nnue(p)
        data = p.read_bytes()
        off = HEADER_BYTES
        for idx, (tc, _, nbytes) in enumerate(specs):
            arr = array.array(tc)
            arr.frombytes(data[off : off + nbytes])
            if sys.byteorder != "little" and tc in ("h", "i"):
                arr.byteswap()
            off += nbytes
            target = accum[idx]
            for k, v in enumerate(arr):
                target[k] += v

    payload_parts: list[bytes] = []
    for idx, (tc, _, _) in enumerate(specs):
        arr = array.array(tc, (round(v / n) for v in accum[idx]))
        if sys.byteorder != "little" and tc in ("h", "i"):
            arr.byteswap()
        payload_parts.append(arr.tobytes())

    payload = b"".join(payload_parts)
    stats = _verify_payload_bounds(payload, f"SWA({n} nets)")
    header = build_v6_header(payload)
    dst_nnue.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_nnue.with_name(dst_nnue.name + ".tmp")
    tmp_dst.write_bytes(header + payload)
    tmp_dst.replace(dst_nnue)
    return stats


_SYNC_LOCK = threading.Lock()


def _atomic_copy2(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    tmp_dst.unlink(missing_ok=True)
    shutil.copy2(src, tmp_dst)
    tmp_dst.replace(dst)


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

    for sb, ckpt_path in find_checkpoints(ckpt_dir, net_id=net_id, require_resumable=False):
        out_name = f"{net_id}_sb{sb:03d}.nnue"
        local_nnue = exports_dir / out_name
        if not local_nnue.exists() or local_nnue.stat().st_size != TOTAL_NNUE_BYTES:
            stats = write_clean_nnue(ckpt_path / "quantised.bin", local_nnue)
            print(
                f"\n[Export] Checkpoint sb={sb:03d} -> {local_nnue.name} "
                f"({TOTAL_NNUE_BYTES:,} bytes, l0w={stats['l0w']}, l1w={stats['l1w']})",
                flush=True,
            )

        if drive_enabled:
            drive_nnue = drive_exports_dir / out_name
            if not drive_nnue.exists() or drive_nnue.stat().st_size != TOTAL_NNUE_BYTES:
                _atomic_copy2(local_nnue, drive_nnue)
                print(f"[Backup] Exported '{out_name}' to Google Drive.", flush=True)

        exported.append(local_nnue)
    return exported


def sync_checkpoints_to_drive(
    ckpt_dir: Path,
    exports_dir: Path,
    drive_enabled: bool,
    net_id: str = NET_ID,
    skip_recent_sec: float = 0.0,
) -> None:
    with _SYNC_LOCK:
        export_periodic_checkpoints(ckpt_dir, exports_dir, drive_enabled, net_id=net_id)
        if not drive_enabled or not ckpt_dir.exists():
            return
        DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for entry in ckpt_dir.iterdir():
            if not entry.is_dir() or not is_resumable_checkpoint(entry):
                continue
            if skip_recent_sec > 0.0:
                latest_mtime = max(
                    (p.stat().st_mtime for p in entry.iterdir() if p.is_file()),
                    default=entry.stat().st_mtime,
                )
                if now - latest_mtime < skip_recent_sec:
                    continue
            dst = DRIVE_BACKUP_DIR / entry.name
            if dst.exists() and is_resumable_checkpoint(dst):
                continue
            tmp_dst = DRIVE_BACKUP_DIR / f".{entry.name}.tmp"
            if tmp_dst.exists():
                shutil.rmtree(tmp_dst, ignore_errors=True)
            shutil.copytree(entry, tmp_dst)
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            tmp_dst.rename(dst)
            print(f"\n[Backup] Synced resumable checkpoint '{entry.name}' to Google Drive.", flush=True)


def export_final_and_swa(
    ckpt_dir: Path,
    exports_dir: Path,
    output_nnue: Path,
    drive_enabled: bool,
    args: argparse.Namespace,
) -> Path | None:
    net_id = args.net_id
    all_ckpts = find_checkpoints(ckpt_dir, net_id=net_id, require_resumable=False)
    if not all_ckpts:
        print("[Export] No completed checkpoint found to export.")
        return None

    sb_last, ckpt_last = all_ckpts[-1]
    stats = write_clean_nnue(ckpt_last / "quantised.bin", output_nnue)
    parse_and_verify_v6_nnue(output_nnue)
    print(
        f"[Export] Final superbatch {sb_last} -> {output_nnue} "
        f"({TOTAL_NNUE_BYTES:,} bytes, l0w={stats['l0w']}, l1w={stats['l1w']}, l2w={stats['l2w']}, l3w={stats['l3w']})"
    )

    drive_exports_dir = DRIVE_BACKUP_DIR / "exports"
    swa_candidates: list[Path] = []
    for sb in range(args.swa_start, args.swa_end + 1):
        fname = f"{net_id}_sb{sb:03d}.nnue"
        local_p = exports_dir / fname
        drive_p = drive_exports_dir / fname
        if local_p.is_file() and local_p.stat().st_size == TOTAL_NNUE_BYTES:
            swa_candidates.append(local_p)
        elif drive_enabled and drive_p.is_file() and drive_p.stat().st_size == TOTAL_NNUE_BYTES:
            swa_candidates.append(drive_p)
    swa_nnue = output_nnue.with_name(f"{net_id}_swa.nnue")
    if len(swa_candidates) >= 2:
        swa_stats = average_swa_nnues(swa_candidates, swa_nnue)
        parse_and_verify_v6_nnue(swa_nnue)
        print(
            f"[SWA] Averaged {len(swa_candidates)} checkpoints (sb{args.swa_start}..{args.swa_end}) -> "
            f"{swa_nnue} (l0w={swa_stats['l0w']}, l1w={swa_stats['l1w']})"
        )

    if drive_enabled:
        DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        _atomic_copy2(output_nnue, DRIVE_BACKUP_DIR / output_nnue.name)
        if swa_nnue.exists():
            _atomic_copy2(swa_nnue, DRIVE_BACKUP_DIR / swa_nnue.name)
        print(f"[Export] Copied final & SWA nets to Google Drive: {DRIVE_BACKUP_DIR}")

    print("\n[Selection] Recommended top-checkpoint gauntlet candidates:")
    for cand_sb in (140, 170, 200):
        fname = f"{net_id}_sb{cand_sb:03d}.nnue"
        p = exports_dir / fname
        dp = drive_exports_dir / fname
        if p.exists():
            print(f"  - sb{cand_sb:03d}: {p}")
        elif drive_enabled and dp.exists():
            print(f"  - sb{cand_sb:03d}: {dp}")
    if swa_nnue.exists():
        print(f"  - SWA  : {swa_nnue}")

    return output_nnue


# ==============================================================================
# OFFLINE SELF-TEST (DRY RUN WITHOUT GPU OR FASTCHESS)
# ==============================================================================
def run_self_test() -> None:
    import tempfile

    print("[SelfTest] Running offline V6-B exporter, header, CRC32, SWA & calibration validation...")
    rng = random.Random(20261220)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        # 1. Synthetic quantised.bin -> write_clean_nnue -> parse_and_verify_v6_nnue
        l0w = array.array("h", (rng.randint(-500, 500) for _ in range(N_L0W)))
        l0b = array.array("h", (rng.randint(-200, 200) for _ in range(N_L0B)))
        l1w = array.array("b", (rng.randint(-120, 120) for _ in range(N_L1W)))
        l1b = array.array("i", (rng.randint(-4000, 4000) for _ in range(N_L1B)))
        l2w = array.array("b", (rng.randint(-120, 120) for _ in range(N_L2W)))
        l2b = array.array("i", (rng.randint(-8000, 8000) for _ in range(N_L2B)))
        l3w = array.array("b", (rng.randint(-120, 120) for _ in range(N_L3W)))
        l3b = array.array("i", (rng.randint(-8000, 8000) for _ in range(N_L3B)))
        raw_q = b"".join(x.tobytes() for x in (l0w, l0b, l1w, l1b, l2w, l2b, l3w, l3b)) + BULLET_TAIL_MAGIC

        q_path = tdir / "quantised.bin"
        q_path.write_bytes(raw_q)
        nnue_a = tdir / "net_a.nnue"
        write_clean_nnue(q_path, nnue_a)
        stats_a = parse_and_verify_v6_nnue(nnue_a)
        assert nnue_a.stat().st_size == TOTAL_NNUE_BYTES

        # Verify repacking of l1w[c*4+s, j] -> packed[c, j, s]
        data_a = nnue_a.read_bytes()
        off_l1w = HEADER_BYTES + L0W_BYTES + L0B_BYTES
        packed_l1w = array.array("b")
        packed_l1w.frombytes(data_a[off_l1w : off_l1w + L1W_BYTES])
        assert packed_l1w[(3 * L1_OUT + 7) * 4 + 2] == l1w[(3 * 4 + 2) * L1_OUT + 7]

        # 2. SWA averaging
        nnue_b = tdir / "net_b.nnue"
        shutil.copy2(nnue_a, nnue_b)
        swa_out = tdir / "net_swa.nnue"
        average_swa_nnues([nnue_a, nnue_b], swa_out)
        parse_and_verify_v6_nnue(swa_out)
        assert swa_out.read_bytes() == data_a, "SWA of identical nets must be bit-exact"

        # 3. Checkpoint separation check (quantised.bin only vs resumable)
        ckpt_export_only = tdir / f"{NET_ID}-010"
        ckpt_export_only.mkdir()
        (ckpt_export_only / "quantised.bin").write_bytes(raw_q)
        assert is_exportable_checkpoint(ckpt_export_only)
        assert not is_resumable_checkpoint(ckpt_export_only)
        (ckpt_export_only / "weights.bin").write_bytes(b"\x01" * 16)
        (ckpt_export_only / "optimiser_state").write_bytes(b"\x01" * 16)
        assert is_resumable_checkpoint(ckpt_export_only)

        # 4. Synthetic val.data EVAL_SCALE calibration (true S = 175.0)
        val_path = tdir / "val.data"
        true_s = 175.0
        with open(val_path, "wb") as f:
            for i in range(2000):
                cp = rng.randint(-600, 600)
                p = _sigmoid(cp / true_s)
                res = 2 if rng.random() < p else 0
                occ = (1 << 28) - 1 if i % 3 == 0 else ((1 << 18) - 1 if i % 3 == 1 else (1 << 8) - 1)
                f.write(BULLET_RECORD_STRUCT.pack(occ, b"\x00" * 16, cp, res, 4, 60, b"\x00\x00\x00"))
        solved_s = calibrate_eval_scale(val_path, max_samples=2000)
        phases = analyze_val_phases(val_path, max_samples=2000)
        assert 120.0 <= solved_s <= 250.0, f"Unexpected calibrated scale: {solved_s}"
        assert sum(phases.values()) == 2000

        # 5. Rust main.rs generation check
        ns = parse_args(["--smoke"])
        rs = generate_main_rs(ns, solved_s)
        assert "pairwise_mul" in rs and "power_error" in rs and "Warmup" in rs
        assert f"quantise::<i32>({L1B_SCALE})" in rs
        assert f"quantise::<i32>({L2B_SCALE})" in rs

        # 6. Blended dataset interleaving + cleanup check
        pri_f = tdir / "train_primary.data"
        tac_f = tdir / "train_tactical.data"
        blend_out = tdir / "train.data"
        pri_rec = b"P" * BULLET_RECORD_BYTES
        tac_rec = b"T" * BULLET_RECORD_BYTES
        pri_f.write_bytes(pri_rec * 8500)
        tac_f.write_bytes(tac_rec * 1500)
        interleave_blended_dataset(pri_f, tac_f, blend_out, 0.15)
        assert not pri_f.exists() and not tac_f.exists(), "Source files must be cleaned up after blend"
        b_data = blend_out.read_bytes()
        assert len(b_data) == 10000 * BULLET_RECORD_BYTES
        assert b_data[: 850 * BULLET_RECORD_BYTES] == pri_rec * 850
        assert b_data[850 * BULLET_RECORD_BYTES : 1000 * BULLET_RECORD_BYTES] == tac_rec * 150

        # 7. install_deps() rustup shim recovery check (mocked)
        from unittest import mock

        calls: list[str] = []
        rustc_attempts = {"n": 0}

        def fake_subproc_run(cmd, **kwargs):
            if cmd[0] == "rustc":
                rustc_attempts["n"] += 1
                if rustc_attempts["n"] == 1:
                    raise subprocess.CalledProcessError(1, cmd, stderr="rustup could not choose a version of rustc")
                return subprocess.CompletedProcess(cmd, 0, stdout="rustc 1.88.0 (abc 2025-01-01)\n", stderr="")
            if cmd[0] == "cargo":
                if rustc_attempts["n"] <= 1:
                    raise subprocess.CalledProcessError(1, cmd, stderr="rustup could not choose a version of cargo")
                return subprocess.CompletedProcess(cmd, 0, stdout="cargo 1.88.0 (abc 2025-01-01)\n", stderr="")
            raise FileNotFoundError(cmd[0])

        def fake_which(name, path=None):
            if name in ("zstd", "curl", "git", "cc", "rustup"):
                return f"/usr/bin/{name}"
            if name == "cargo":
                return "/root/.cargo/bin/cargo"
            return None

        with (
            mock.patch.object(shutil, "which", side_effect=fake_which),
            mock.patch.object(subprocess, "run", side_effect=fake_subproc_run),
            mock.patch(__name__ + ".run", side_effect=lambda cmd, env=None, check=True: calls.append(cmd) or 0),
        ):
            install_deps({"PATH": "/usr/bin"})
        assert any("rustup toolchain install stable && rustup default stable" in c for c in calls), (
            f"Expected rustup toolchain install fallback, got: {calls}"
        )

    print(f"[SelfTest] ALL PASSED! (stats_a l0w={stats_a['l0w']}, l1w={stats_a['l1w']}, calibrated_S={solved_s})")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.print_layout:
        print(format_layout_doc())
        return
    if args.print_colab_instructions:
        print(format_colab_instructions())
        return
    if args.self_test:
        run_self_test()
        return

    print(format_layout_doc())
    print()

    ckpt_dir = args.work_dir / "checkpoints"
    exports_dir = args.work_dir / "exports"
    drive_enabled = mount_drive(args.no_drive)
    env = setup_cuda_env()
    env = install_deps(env)
    train_path, val_path = download_datasets(env, args)

    if args.eval_scale == "auto":
        if val_path is not None and val_path.exists():
            eval_scale = calibrate_eval_scale(val_path)
            analyze_val_phases(val_path)
        else:
            eval_scale = DEFAULT_EVAL_SCALE
            print(f"[Calibrate] val.data unavailable; using default EVAL_SCALE={eval_scale}")
    else:
        eval_scale = float(args.eval_scale)
        if val_path is not None and val_path.exists():
            analyze_val_phases(val_path)

    binary = setup_bullet_trainer(env, args, eval_scale)

    start_superbatch = 1
    resume_ckpt = ""
    if not args.fresh:
        local_latest = find_latest_checkpoint(ckpt_dir, net_id=args.net_id, require_resumable=True)
        drive_latest = (
            find_latest_checkpoint(DRIVE_BACKUP_DIR, net_id=args.net_id, require_resumable=True)
            if drive_enabled
            else None
        )
        if local_latest and drive_latest:
            chosen = local_latest if local_latest[0] >= drive_latest[0] else drive_latest
        else:
            chosen = local_latest or drive_latest

        if chosen is not None:
            sb, ckpt_path = chosen
            if ckpt_path.parent != ckpt_dir:
                local_copy = ckpt_dir / ckpt_path.name
                if not local_copy.exists() or not is_resumable_checkpoint(local_copy):
                    print(f"[Resume] Restoring '{ckpt_path.name}' from Drive to local SSD...")
                    tmp_restore = ckpt_dir / f".{ckpt_path.name}.restore_tmp"
                    if tmp_restore.exists():
                        shutil.rmtree(tmp_restore, ignore_errors=True)
                    shutil.copytree(ckpt_path, tmp_restore)
                    if local_copy.exists():
                        shutil.rmtree(local_copy, ignore_errors=True)
                    tmp_restore.replace(local_copy)
                ckpt_path = local_copy
            start_superbatch = sb + 1
            resume_ckpt = str(ckpt_path)
            print(f"[Resume] Found resumable checkpoint at superbatch {sb}. Next superbatch: {start_superbatch}")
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
                sync_checkpoints_to_drive(
                    ckpt_dir, exports_dir, drive_enabled, net_id=args.net_id, skip_recent_sec=2.0
                )
            except Exception as exc:
                print(f"\n[Backup] Warning: {exc}", flush=True)

    sync_thread = threading.Thread(target=backup_loop, daemon=True)
    sync_thread.start()

    t0 = time.time()
    try:
        print(f"\n[Train] Starting {args.net_id} (superbatches {start_superbatch}..={args.superbatches}, eval_scale={eval_scale})...")
        run(f"'{binary}'", env=train_env)
    finally:
        stop_sync.set()
        sync_thread.join(timeout=30.0)
        sync_checkpoints_to_drive(ckpt_dir, exports_dir, drive_enabled, net_id=args.net_id)

    elapsed = time.time() - t0
    print(f"\n[Done] Training finished in {elapsed / 60:.1f} minutes.")
    export_final_and_swa(ckpt_dir, exports_dir, args.output_nnue, drive_enabled, args)


if __name__ == "__main__":
    main()
