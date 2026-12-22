# %% [markdown]
# # Rista NNUE v8 Training on Google Colab (A100 80 GB + jw1912/bullet Rust CUDA)
#
# - **Architecture**: `(768 * 8 -> 768)x2 -> 8` with SCReLU (`QA = 255`, `QB = 64`, `CPP_EVAL_SCALE = 100`)
#   - 100% drop-in compatible with `Rista 8.0` (`main` @ `7f0eff9`) without any C++ `src/` edits
#   - `9,463,312` bytes (`9.025 MiB`), `11.41 MiB` 1T hot working set <= `12.00 MiB` L3 on `i5-1245U`
# - **Input Buckets**: `ChessBucketsMirrored` (`K = 8` horizontally mirrored king buckets) + `l0f` factoriser (`768 -> 768`) merged into `l0w` on export
# - **Output Buckets**: `MaterialCount<8>` (8 material-phase output heads)
# - **Dataset & Validation**: `11` shards (`1.375B` positions, `+37.5%` vs `v5`) from `linrock/bullet-training-data` S2 (`iter-1..11`) + disjoint `5M`-position validation set (`iter-12`)
# - **Scale Calibration**: `S2` `wdl-pdist` (`+1Q ~= 3,680`) with `eval_scale = 400.0` naturally produces `+1Q ~= 897 cp` (`npm`-scaled) in C++ (`EVAL_SCALE = 100`) without `l1w` clipping
# - **Schedule**: `300` superbatches (`30B` positions seen), `Warmup(1000 batches) + CosineDecayLR(1e-3 -> 5e-6)`, `LinearWDL(0.30 -> 0.65)`, `power_error(2.5)`, `save_rate = 10`
# - **Post-Training**: SWA checkpoint averaging (`sb260..sb300`), C++ parity & `+1Q`/`startpos` calibration gate, Google Drive backup, and `.zip` export
#
# ## Quick Google Colab Cell Usage
# ```python
# # Cell 1: Mount Drive & Clone repo
# from google.colab import drive
# drive.mount('/content/drive')
# !git clone -b nnue-v8-train https://github.com/<your-user>/Rista_beta_3.7.git /content/Rista
# %cd /content/Rista
#
# # Cell 2 (optional): Fast smoke test (~2-3 min)
# !python tools/colab_bullet_train_v8.py --smoke
#
# # Cell 3: Full training (1.375B positions + 5M val, 300 superbatches)
# !python tools/colab_bullet_train_v8.py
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
import zipfile
from pathlib import Path

# ==============================================================================
# ARCHITECTURE & QUANTIZATION CONSTANTS (MUST MATCH src/nnue.h & src/nnue.cpp)
# ==============================================================================
NET_ID = "rista_v8_768_k8_b8"
INPUT_SIZE = 768
NUM_INPUT_BUCKETS = 8
FEATURE_SIZE = INPUT_SIZE * NUM_INPUT_BUCKETS  # 768 * 8 = 6,144
HL_SIZE = 768
NUM_OUTPUT_BUCKETS = 8
QA = 255
QB = 64
EVAL_SCALE = 400.0
CPP_EVAL_SCALE = 100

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
# DEFAULT DATASET & SCHEDULE (A100 80 GB / L4 / T4)
# ==============================================================================
# Standard Chess ONLY (Lc0 T77nov & T79 mar-apr-may, deduplicated, filtered, wdl-pdist).
# Each bullet ChessBoard record is exactly 32 bytes.
# 1_375_000_000 positions = 44.0 GB across 11 shards (125M each).
# Separate disjoint validation shard (iter-12): 5_000_000 positions = 160 MB.
DEFAULT_POSITIONS = 1_375_000_000
DEFAULT_TARGET_POSITIONS = DEFAULT_POSITIONS
DEFAULT_DATASET_URLS = [
    f"https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/"
    f"test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-{i}.bullet.bin.zst"
    for i in range(1, 12)
]
DEFAULT_VAL_POSITIONS = 5_000_000
DEFAULT_VAL_URL = (
    "https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/S2/"
    "test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist.iter-12.bullet.bin.zst"
)
DEFAULT_VAL_FREQ = 256

DEFAULT_BATCH_SIZE = 16_384
DEFAULT_BATCHES_PER_SUPERBATCH = 6104  # ~100M positions per superbatch
DEFAULT_SUPERBATCHES = 300
DEFAULT_SAVE_RATE = 10
DEFAULT_WARMUP_BATCHES = 1000
DEFAULT_INITIAL_LR = 0.001
DEFAULT_FINAL_LR = 0.000005
DEFAULT_WDL_PROPORTION = 0.55
DEFAULT_WDL_START = 0.30
DEFAULT_WDL_END = 0.65
DEFAULT_LOSS_POWER = 2.5
DEFAULT_SWA_START = 260
DEFAULT_SWA_END = 300
DEFAULT_CPU_THREADS = 6

DEFAULT_WORK_DIR = Path("/content/bullet_train_v8")
DEFAULT_DATA_DIR = Path("/content/data_v8")
DRIVE_MOUNT = Path("/content/drive")
DRIVE_BACKUP_DIR = DRIVE_MOUNT / "MyDrive" / "Rista_NNUE_v8_Checkpoints"

OPTIMISER_STATE_FILES = ("weights.bin", "momentum.bin", "velocity.bin")

# Standard calibration FENs matching Rista C++ eval
CALIBRATION_FENS: list[tuple[str, str]] = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("+1P", "rnbqkbnr/pppp1ppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("+1N", "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("+1B", "rn1qkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("+1R", "1nbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("+1Q", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("-1Q", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"),
    ("KQ_vs_K", "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1"),
]


def format_bucket_layout_rust() -> str:
    rows = []
    for r in range(8):
        chunk = ", ".join(str(x) for x in BUCKET_LAYOUT[r * 4 : (r + 1) * 4])
        rows.append(f"        {chunk},")
    return "\n".join(rows)


def format_layout_doc() -> str:
    return f"""
Rista NNUE v8 Binary Layout ({NET_ID}.nnue)
==================================================
Architecture : ({INPUT_SIZE} * {NUM_INPUT_BUCKETS} -> {HL_SIZE}) x 2 -> {NUM_OUTPUT_BUCKETS} (SCReLU, ChessBucketsMirrored<{NUM_INPUT_BUCKETS}>, MaterialCount<{NUM_OUTPUT_BUCKETS}>)
Factoriser   : l0f ({INPUT_SIZE} -> {HL_SIZE}) merged into l0w on export (l0w + l0f), both clamped to [-0.99, 0.99]
Quantization : QA = {QA}, QB = {QB}, Bullet EVAL_SCALE = {int(EVAL_SCALE)} (C++ engine uses {CPP_EVAL_SCALE})
Endianness   : Little-endian raw binary (matches bullet_lib SavedFormat & src/nnue.cpp)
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
           Weights clamped during AdamW training to [-1.98, 1.98] -> [-127, 127] (C++ rejects |l1w| > 128).
  4. l1b : int16_t[{NUM_OUTPUT_BUCKETS}]                  = {L1B_BYTES:>9,} bytes  (offset {L0W_BYTES + L0B_BYTES + L1W_BYTES})
           Scale = QA * QB ({QA * QB}), one bias per material bucket 0..{NUM_OUTPUT_BUCKETS - 1}

C++ AVX2 Inference Formula (src/nnue.cpp:434 + src/eval.cpp:323):
  sum_i32 = dot(screlu(stm), l1w[bucket][0..{HL_SIZE}]) + dot(screlu(ntm), l1w[bucket][{HL_SIZE}..{2 * HL_SIZE}])
  raw_cp  = ((sum_i32 / QA + int32_t(l1b[bucket])) * {CPP_EVAL_SCALE}) / (QA * QB)
  npm_cp  = (raw_cp * (310 + min(62, npm))) / 372
""".strip()


def format_colab_instructions() -> str:
    return f"""
=== Google Colab Cell Instructions (A100 80 GB) ===

Cell 1 — Mount Drive & Clone Repo:
  from google.colab import drive
  drive.mount('/content/drive')
  !git clone -b nnue-v8-train https://github.com/<your-user>/Rista_beta_3.7.git /content/Rista
  %cd /content/Rista

Cell 2 — Fast Smoke Test (~2-3 min; verifies CUDA, Rust build, streaming, export & C++ parity):
  !python tools/colab_bullet_train_v8.py --smoke

Cell 3 — Full Training (1.375B train + 5M val, 300 SB, Warmup+Cosine, LinearWDL 0.30->0.65, power=2.5, SWA):
  !python tools/colab_bullet_train_v8.py

Optional Flags:
  !python tools/colab_bullet_train_v8.py --threads 8 --val-freq 512
  !python tools/colab_bullet_train_v8.py --verify-nnue /path/to/rista_v8_768_k8_b8.nnue
""".strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Train Rista NNUE v8 ((768*8->{HL_SIZE})x2->8 SCReLU, ChessBucketsMirrored<8> + l0f, "
            "MaterialCount<8>) with jw1912/bullet Rust CUDA on Google Colab."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    mode_group = parser.add_argument_group("Mode & Info")
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke-test mode (1M train + 100K val positions, 2 tiny superbatches) to verify build, export & parity.",
    )
    mode_group.add_argument(
        "--verify-nnue",
        type=Path,
        default=None,
        help="Verify an existing .nnue file (bounds + C++ parity + startpos/+1Q calibration) and exit.",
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
        help="Total training positions to stream from HuggingFace shards.",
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

    sched_group = parser.add_argument_group("Training Schedule & SWA")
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
    sched_group.add_argument(
        "--warmup-batches",
        type=int,
        default=DEFAULT_WARMUP_BATCHES,
        help="LR warmup batches within superbatch 1 (0 disables warmup; must be <= --batches-per-superbatch).",
    )
    sched_group.add_argument("--initial-lr", type=float, default=DEFAULT_INITIAL_LR, help="Peak learning rate.")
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
    sched_group.add_argument(
        "--loss-power",
        type=float,
        default=DEFAULT_LOSS_POWER,
        help="Power-law error exponent (2.5 recommended; 2.0 uses squared_error).",
    )
    sched_group.add_argument("--eval-scale", type=float, default=EVAL_SCALE, help="Bullet training eval scale.")
    sched_group.add_argument("--swa-start", type=int, default=DEFAULT_SWA_START, help="First superbatch for SWA averaging.")
    sched_group.add_argument("--swa-end", type=int, default=DEFAULT_SWA_END, help="Last superbatch for SWA averaging.")
    sched_group.add_argument("--no-swa", action="store_true", help="Disable SWA checkpoint averaging.")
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
    path_group.add_argument("--no-zip", action="store_true", help="Disable final .zip bundle export.")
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
        args.dataset_urls = list(args.dataset_urls[:1])
        if args.val_positions > 0:
            args.val_positions = 100_000
        args.val_freq = 32
        args.batch_size = 4096
        args.batches_per_superbatch = 64
        args.superbatches = 2
        args.save_rate = 1
        args.warmup_batches = 16
        args.swa_start = 1
        args.swa_end = 2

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
    if args.warmup_batches < 0:
        parser.error("--warmup-batches must be >= 0")
    if args.warmup_batches > args.batches_per_superbatch:
        parser.error(
            f"--warmup-batches ({args.warmup_batches}) must be <= --batches-per-superbatch "
            f"({args.batches_per_superbatch}) because bullet_lib lr::Warmup only runs during superbatch 1."
        )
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
    if args.loss_power <= 0:
        parser.error("--loss-power must be positive")
    if args.eval_scale <= 0:
        parser.error("--eval-scale must be positive")
    if args.swa_start <= 0 or args.swa_end < args.swa_start:
        parser.error("--swa-start must be positive and <= --swa-end")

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

    if args.warmup_batches > 0:
        return f"""lr::Warmup {{
            inner: {base},
            warmup_batches: {args.warmup_batches},
        }}"""
    return base


def build_wdl_scheduler_rust(args: argparse.Namespace) -> str:
    if args.wdl_scheduler == "linear":
        return f"wdl::LinearWDL {{ start: {args.wdl_start}f32, end: {args.wdl_end}f32 }}"
    return f"wdl::ConstantWDL {{ value: {args.wdl_proportion}f32 }}"


def build_loss_fn_rust(args: argparse.Namespace) -> str:
    if abs(args.loss_power - 2.0) < 1e-6:
        return "output.sigmoid().squared_error(target)"
    return f"output.sigmoid().power_error(target, {args.loss_power}f32)"


def generate_main_rs(args: argparse.Namespace) -> str:
    lr_expr = build_lr_scheduler_rust(args)
    wdl_expr = build_wdl_scheduler_rust(args)
    loss_expr = build_loss_fn_rust(args)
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
        .loss_fn(|output, target| {loss_expr})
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
    trainer_dir = work_dir / "train_rista_v8"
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
name = "train_rista_v8"
version = "0.1.0"
edition = "2024"

[dependencies]
bullet_lib = {{ path = "{bullet_dir}/crates/bullet_lib", features = ["cuda"] }}
"""
    (trainer_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (trainer_dir / "src" / "main.rs").write_text(generate_main_rs(args), encoding="utf-8")

    print("[Build] Compiling train_rista_v8 (--release, CUDA)...")
    run(f"cd '{trainer_dir}' && cargo build --release", env=env)
    binary = trainer_dir / "target" / "release" / "train_rista_v8"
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


# ==============================================================================
# CHECKPOINT DISCOVERY (SUPPORTS BOTH LEGACY FLAT AND optimiser_state/ SUBDIR)
# ==============================================================================
def _has_opt_files(directory: Path) -> bool:
    return all((directory / f).is_file() and (directory / f).stat().st_size > 0 for f in OPTIMISER_STATE_FILES)


def is_exportable_checkpoint(ckpt_dir: Path) -> bool:
    q = ckpt_dir / "quantised.bin"
    return q.is_file() and q.stat().st_size >= RAW_NET_BYTES


def is_resumable_checkpoint(ckpt_dir: Path) -> bool:
    if not ckpt_dir.is_dir():
        return False
    opt_sub = ckpt_dir / "optimiser_state"
    return _has_opt_files(opt_sub) or _has_opt_files(ckpt_dir)


def find_checkpoints(
    search_dir: Path,
    net_id: str = NET_ID,
    require_resumable: bool = False,
) -> list[tuple[int, Path]]:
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
    search_dir: Path,
    net_id: str = NET_ID,
    require_resumable: bool = True,
) -> tuple[int, Path] | None:
    found = find_checkpoints(search_dir, net_id=net_id, require_resumable=require_resumable)
    return found[-1] if found else None


# ==============================================================================
# BINARY VERIFICATION, SWA AVERAGING & C++ PARITY / CALIBRATION CHECKER
# ==============================================================================
def _read_i16_arrays(nnue_path: Path) -> tuple[array.array, array.array, array.array, array.array]:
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
    return l0w, l0b, l1w, l1b


def verify_nnue_binary(nnue_path: Path) -> dict[str, tuple[int, int]]:
    """Verify Bullet quantised.bin / .nnue layout, optional 48-byte 'bullet'x8 tail padding, and int16_t bounds."""
    l0w, l0b, l1w, l1b = _read_i16_arrays(nnue_path)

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

    # C++ src/nnue.cpp:37 strictly rejects |l1w| > 128
    if l1w_min < -128 or l1w_max > 128:
        raise RuntimeError(
            f"l1w out of C++ src/nnue.cpp range [-128, 128]: [{l1w_min}, {l1w_max}]"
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


def average_swa_nnues(nnue_paths: list[Path], dst_nnue: Path) -> dict[str, tuple[int, int]]:
    """Compute SWA checkpoint average across exported .nnue files and write verified 9,463,312-byte output."""
    if not nnue_paths:
        raise RuntimeError("No .nnue files provided for SWA.")
    n = len(nnue_paths)
    n_total = (RAW_NET_BYTES) // 2
    accum = [0] * n_total

    for path in nnue_paths:
        verify_nnue_binary(path)
        vals = array.array("h")
        vals.frombytes(path.read_bytes()[:RAW_NET_BYTES])
        if sys.byteorder != "little":
            vals.byteswap()
        for i, v in enumerate(vals):
            accum[i] += v

    averaged = array.array("h", (int(round(s / n)) for s in accum))
    if sys.byteorder != "little":
        averaged.byteswap()

    dst_nnue.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_nnue.with_suffix(".nnue.tmp")
    tmp_dst.write_bytes(averaged.tobytes())
    stats = verify_nnue_binary(tmp_dst)
    tmp_dst.replace(dst_nnue)
    return stats


# ==============================================================================
# EXACT C++ PARITY EVALUATOR (src/nnue.h, src/nnue.cpp, src/eval.cpp)
# ==============================================================================
_FEN_PIECE_MAP: dict[str, tuple[int, int]] = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}
_NPM_WEIGHTS = {1: 3, 2: 3, 3: 5, 4: 9}  # N=3, B=3, R=5, Q=9 (`src/board.cpp:167`)


def _trunc_div(a: int, b: int) -> int:
    """C++ signed integer division (truncates toward zero)."""
    return int(a / b)


def _king_bucket_hm(perspective: int, ksq: int) -> int:
    ksq_p = ksq if perspective == 0 else (ksq ^ 56)
    hm_bit = 1 if (ksq_p & 4) else 0
    mirrored_ksq = ksq_p ^ (7 if hm_bit else 0)
    half_idx = ((mirrored_ksq >> 3) << 2) | (mirrored_ksq & 3)
    return (BUCKET_LAYOUT[half_idx] << 1) | hm_bit


def _feature_idx(perspective: int, bucket: int, hm: int, pc: int, pt: int, sq: int) -> int:
    color_offset = 0 if pc == perspective else 384
    sq_p = (sq if perspective == 0 else (sq ^ 56)) ^ hm
    return bucket * INPUT_SIZE + color_offset + pt * 64 + sq_p


def _parse_fen(fen: str) -> tuple[int, list[tuple[int, int, int]]]:
    parts = fen.strip().split()
    board_str = parts[0]
    stm = 0 if (len(parts) < 2 or parts[1] == "w") else 1
    pieces: list[tuple[int, int, int]] = []
    rank = 7
    file_idx = 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file_idx = 0
        elif ch.isdigit():
            file_idx += int(ch)
        else:
            pc, pt = _FEN_PIECE_MAP[ch]
            sq = rank * 8 + file_idx
            pieces.append((pc, pt, sq))
            file_idx += 1
    return stm, pieces


class CppParityEvaluator:
    """Bit-for-bit Python reference matching src/nnue.cpp::evaluate + src/eval.cpp npm scaling."""

    def __init__(self, nnue_path: Path) -> None:
        self.stats = verify_nnue_binary(nnue_path)
        self.l0w, self.l0b, self.l1w, self.l1b = _read_i16_arrays(nnue_path)

    def evaluate_fen(self, fen: str) -> tuple[int, int]:
        """Return (raw_nnue_cp, npm_scaled_cp) matching src/nnue.cpp:434 & src/eval.cpp:323."""
        stm, pieces = _parse_fen(fen)
        w_ksq = next(sq for pc, pt, sq in pieces if pc == 0 and pt == 5)
        b_ksq = next(sq for pc, pt, sq in pieces if pc == 1 and pt == 5)

        w_bh = _king_bucket_hm(0, w_ksq)
        b_bh = _king_bucket_hm(1, b_ksq)
        w_bucket, w_hm = w_bh >> 1, (7 if (w_bh & 1) else 0)
        b_bucket, b_hm = b_bh >> 1, (7 if (b_bh & 1) else 0)

        acc_w = list(self.l0b)
        acc_b = list(self.l0b)

        for pc, pt, sq in pieces:
            iw = _feature_idx(0, w_bucket, w_hm, pc, pt, sq)
            ib = _feature_idx(1, b_bucket, b_hm, pc, pt, sq)
            off_w = iw * HL_SIZE
            off_b = ib * HL_SIZE
            l0w = self.l0w
            for i in range(HL_SIZE):
                acc_w[i] += l0w[off_w + i]
                acc_b[i] += l0w[off_b + i]

        total_pieces = len(pieces)
        out_bucket = max(0, min(NUM_OUTPUT_BUCKETS - 1, (total_pieces - 2) // 4))
        stm_acc = acc_w if stm == 0 else acc_b
        ntm_acc = acc_b if stm == 0 else acc_w

        l1w_off = out_bucket * (2 * HL_SIZE)
        l1w = self.l1w
        sum_i32 = 0
        for i in range(HL_SIZE):
            a = stm_acc[i]
            if a > 0:
                if a > QA:
                    a = QA
                sum_i32 += a * a * l1w[l1w_off + i]
        for i in range(HL_SIZE):
            a = ntm_acc[i]
            if a > 0:
                if a > QA:
                    a = QA
                sum_i32 += a * a * l1w[l1w_off + HL_SIZE + i]

        raw_cp = _trunc_div((_trunc_div(sum_i32, QA) + self.l1b[out_bucket]) * CPP_EVAL_SCALE, QA * QB)

        npm = sum(_NPM_WEIGHTS.get(pt, 0) for _, pt, _ in pieces)
        npm_clamped = min(62, npm)
        npm_cp = _trunc_div(raw_cp * (310 + npm_clamped), 372)
        return raw_cp, npm_cp


def run_calibration_check(nnue_path: Path, enforce_bounds: bool = True) -> dict[str, tuple[int, int]]:
    """Run C++ parity evaluation on calibration FENs and verify +1Q / startpos calibration."""
    ev = CppParityEvaluator(nnue_path)
    results: dict[str, tuple[int, int]] = {}
    print(f"\n[Parity/Calibration] Inspecting {nnue_path.name} (l0w={ev.stats['l0w']}, l1w={ev.stats['l1w']}):")
    for label, fen in CALIBRATION_FENS:
        raw_cp, npm_cp = ev.evaluate_fen(fen)
        results[label] = (raw_cp, npm_cp)
        print(f"  {label:<10s}: raw={raw_cp:+5d} cp | npm_scaled={npm_cp:+5d} cp")

    sp_npm = results["startpos"][1]
    q_npm = results["+1Q"][1]
    if enforce_bounds:
        ok_q = 750 <= q_npm <= 1050
        ok_sp = -30 <= sp_npm <= 90
        if not ok_q or not ok_sp:
            print(
                f"[Parity/Calibration] WARNING: Calibration outside target band "
                f"(startpos={sp_npm} cp, +1Q={q_npm} cp; target +1Q in [750, 1050], startpos in [-30, 90])."
            )
        else:
            print(f"[Parity/Calibration] PASS: startpos={sp_npm} cp, +1Q={q_npm} cp (matches Rista 8.0 search margins).")
    return results


# ==============================================================================
# PERIODIC EXPORT, GOOGLE DRIVE SYNC & ZIP BUNDLE
# ==============================================================================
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
        if not entry.is_dir() or not is_resumable_checkpoint(entry):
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
        print(f"\n[Backup] Synced checkpoint '{entry.name}' to Google Drive.", flush=True)


def export_final_and_swa(
    ckpt_dir: Path,
    exports_dir: Path,
    output_nnue: Path,
    drive_enabled: bool,
    args: argparse.Namespace,
) -> Path | None:
    net_id = getattr(args, "net_id", NET_ID)
    latest = find_latest_checkpoint(ckpt_dir, net_id=net_id, require_resumable=False)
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
    run_calibration_check(output_nnue, enforce_bounds=not args.smoke)

    bundle_files: list[Path] = [output_nnue]

    swa_nnue = output_nnue.with_name(f"{net_id}_swa.nnue")
    if not args.no_swa:
        swa_candidates: list[Path] = []
        for cand_sb in range(args.swa_start, args.swa_end + 1):
            fname = f"{net_id}_sb{cand_sb:03d}.nnue"
            local_p = exports_dir / fname
            drive_p = DRIVE_BACKUP_DIR / "exports" / fname
            if local_p.is_file() and local_p.stat().st_size == RAW_NET_BYTES:
                swa_candidates.append(local_p)
            elif drive_enabled and drive_p.is_file() and drive_p.stat().st_size == RAW_NET_BYTES:
                swa_candidates.append(drive_p)
        if len(swa_candidates) >= 2:
            swa_stats = average_swa_nnues(swa_candidates, swa_nnue)
            print(
                f"[SWA] Averaged {len(swa_candidates)} checkpoints (sb{args.swa_start}..{args.swa_end}) -> "
                f"{swa_nnue} (l0w={swa_stats['l0w']}, l1w={swa_stats['l1w']})"
            )
            run_calibration_check(swa_nnue, enforce_bounds=not args.smoke)
            bundle_files.append(swa_nnue)
        else:
            print(f"[SWA] Skipped (found {len(swa_candidates)} checkpoints in sb{args.swa_start}..{args.swa_end}; need >= 2).")

    for cand_sb in (240, 270, 300):
        cand_p = exports_dir / f"{net_id}_sb{cand_sb:03d}.nnue"
        if cand_p.is_file() and cand_p.stat().st_size == RAW_NET_BYTES:
            bundle_files.append(cand_p)

    zip_path: Path | None = None
    if not args.no_zip:
        zip_path = output_nnue.with_name(f"{net_id}_bundle.zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            seen: set[str] = set()
            for bf in bundle_files:
                if bf.is_file() and bf.name not in seen:
                    zf.write(bf, arcname=bf.name)
                    seen.add(bf.name)
        print(f"[Export] Created bundle zip: {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")

    if drive_enabled:
        DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        for bf in [output_nnue, swa_nnue, zip_path]:
            if bf is not None and bf.is_file():
                shutil.copy2(bf, DRIVE_BACKUP_DIR / bf.name)
        print(f"[Export] Copied final artifacts to Google Drive: {DRIVE_BACKUP_DIR}")

    return output_nnue


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.print_layout:
        print(format_layout_doc())
        return
    if args.print_colab_instructions:
        print(format_colab_instructions())
        return
    if args.verify_nnue is not None:
        run_calibration_check(args.verify_nnue, enforce_bounds=True)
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
    export_final_and_swa(ckpt_dir, exports_dir, args.output_nnue, drive_enabled, args)


if __name__ == "__main__":
    main()
