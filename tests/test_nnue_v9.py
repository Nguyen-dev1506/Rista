#!/usr/bin/env python3
"""Verify Rista NNUE V9 binary format, CRC32 validation, SIMD/Python parity, and bench NPS."""

from __future__ import annotations

import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from colab_bullet_train_v9 import (
    DEFAULT_NETWORK_SCALE,
    FT_SIZE,
    L1_IN,
    L1_OUT,
    L2_IN,
    L2_OUT,
    NUM_INPUT_BUCKETS,
    NUM_OUTPUT_BUCKETS,
    QA,
    Q_L1,
    pack_v9_nnue,
)

BUCKET_LAYOUT = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
]

PIECE_CHAR_MAP = {
    "P": (0, 0), "N": (0, 1), "B": (0, 2), "R": (0, 3), "Q": (0, 4), "K": (0, 5),
    "p": (1, 0), "n": (1, 1), "b": (1, 2), "r": (1, 3), "q": (1, 4), "k": (1, 5),
}
NPM_VALUES = {1: 3, 2: 3, 3: 5, 4: 9}  # N=3, B=3, R=5, Q=9 (matching Board::npm)


def parse_fen(fen: str):
    parts = fen.split()
    board_str, stm_str = parts[0], parts[1]
    pieces = []
    rank, file = 7, 0
    for ch in board_str:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            color, pt = PIECE_CHAR_MAP[ch]
            sq = rank * 8 + file
            pieces.append((color, pt, sq))
            file += 1
    stm = 0 if stm_str == "w" else 1
    return pieces, stm


def king_bucket_hm(perspective: int, ksq: int) -> tuple[int, int]:
    ksq_p = ksq if perspective == 0 else (ksq ^ 56)
    hm_bit = 1 if (ksq_p & 4) else 0
    mirrored = ksq_p ^ (7 if hm_bit else 0)
    half_idx = ((mirrored >> 3) << 2) | (mirrored & 3)
    return BUCKET_LAYOUT[half_idx], (7 if hm_bit else 0)


def feature_idx(perspective: int, bucket: int, hm: int, pc: int, pt: int, sq: int) -> int:
    color_offset = 0 if pc == perspective else 384
    sq_p = (sq if perspective == 0 else (sq ^ 56)) ^ hm
    return bucket * 768 + color_offset + pt * 64 + sq_p


def build_synthetic_weights(seed: int = 42):
    rng = random.Random(seed)
    l0w = [rng.randint(-40, 40) for _ in range(768 * NUM_INPUT_BUCKETS * FT_SIZE)]
    l0b = [rng.randint(-20, 20) for _ in range(FT_SIZE)]
    l1w = [rng.randint(-60, 60) for _ in range(NUM_OUTPUT_BUCKETS * L1_IN * L1_OUT)]
    l1b = [rng.uniform(-0.3, 0.3) for _ in range(NUM_OUTPUT_BUCKETS * L1_OUT)]
    l2w = [rng.uniform(-0.25, 0.25) for _ in range(NUM_OUTPUT_BUCKETS * L2_OUT * L2_IN)]
    l2b = [rng.uniform(-0.2, 0.2) for _ in range(NUM_OUTPUT_BUCKETS * L2_OUT)]
    l3w = [rng.uniform(-0.4, 0.4) for _ in range(NUM_OUTPUT_BUCKETS * L2_OUT)]
    l3b = [rng.uniform(-0.2, 0.2) for _ in range(NUM_OUTPUT_BUCKETS)]

    payload = (
        struct.pack(f"<{len(l0w)}h", *l0w)
        + struct.pack(f"<{len(l0b)}h", *l0b)
        + struct.pack(f"<{len(l1w)}b", *l1w)
        + struct.pack(f"<{len(l1b)}f", *l1b)
        + struct.pack(f"<{len(l2w)}f", *l2w)
        + struct.pack(f"<{len(l2b)}f", *l2b)
        + struct.pack(f"<{len(l3w)}f", *l3w)
        + struct.pack(f"<{len(l3b)}f", *l3b)
    )
    return payload, (l0w, l0b, l1w, l1b, l2w, l2b, l3w, l3b)


def eval_v9_reference(fen: str, weights) -> int:
    l0w, l0b, l1w, l1b, l2w, l2b, l3w, l3b = weights
    pieces, stm = parse_fen(fen)
    wksq = next(sq for c, pt, sq in pieces if c == 0 and pt == 5)
    bksq = next(sq for c, pt, sq in pieces if c == 1 and pt == 5)

    wb, whm = king_bucket_hm(0, wksq)
    bb, bhm = king_bucket_hm(1, bksq)

    acc_w = list(l0b)
    acc_b = list(l0b)
    for c, pt, sq in pieces:
        iw = feature_idx(0, wb, whm, c, pt, sq)
        ib = feature_idx(1, bb, bhm, c, pt, sq)
        w_off = iw * FT_SIZE
        b_off = ib * FT_SIZE
        for i in range(FT_SIZE):
            acc_w[i] += l0w[w_off + i]
            acc_b[i] += l0w[b_off + i]

    acc_stm = acc_w if stm == 0 else acc_b
    acc_ntm = acc_b if stm == 0 else acc_w

    def pairwise(half):
        out = []
        for i in range(256):
            a = max(0, min(QA, half[i]))
            b = max(0, min(QA, half[i + 256]))
            out.append((a * b) >> 9)
        return out

    l1_in = pairwise(acc_stm) + pairwise(acc_ntm)
    bucket = max(0, min(7, (len(pieces) - 2) // 4))

    # L1: [bucket][out_16][in_512] (matching Bullet SavedFormat::id("l1w").transpose())
    l1_acc = [0] * L1_OUT
    b_off = bucket * L1_OUT * L1_IN
    for o in range(L1_OUT):
        row = b_off + o * L1_IN
        s = 0
        for i in range(L1_IN):
            u = l1_in[i]
            if u != 0:
                s += u * l1w[row + i]
        l1_acc[o] = s

    dequant = 512.0 / (QA * QA * Q_L1)
    l1_b_off = bucket * L1_OUT
    x = []
    for o in range(L1_OUT):
        v = l1_acc[o] * dequant + l1b[l1_b_off + o]
        x.append(max(0.0, min(1.0, v)))
    l2_in = [v * v for v in x] + x  # SCReLU + CReLU

    # L2: [bucket][out_32][in_32]
    l2_out = []
    l2_w_off = bucket * L2_OUT * L2_IN
    l2_b_off = bucket * L2_OUT
    for o in range(L2_OUT):
        s = l2b[l2_b_off + o]
        row = l2_w_off + o * L2_IN
        for i in range(L2_IN):
            s += l2_in[i] * l2w[row + i]
        l2_out.append(max(0.0, min(1.0, s)))

    # L3: [bucket][in_32]
    l3_w_off = bucket * L2_OUT
    out = l3b[bucket]
    for i in range(L2_OUT):
        out += l2_out[i] * l3w[l3_w_off + i]

    nnue_eval = int(round(out * DEFAULT_NETWORK_SCALE))

    # Match Eval::evaluate npm scaling (for positions with majors & not OCB)
    npm = min(62, sum(NPM_VALUES.get(pt, 0) for _, pt, _ in pieces))
    return int(nnue_eval * (310 + npm) / 372)


def run_uci(cmds: list[str], engine_path: Path, timeout: int = 60) -> str:
    proc = subprocess.run(
        [str(engine_path)],
        input="\n".join(cmds + ["quit"]) + "\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    return proc.stdout


def main() -> int:
    engine = ROOT / "rista.exe"
    if not engine.exists():
        print("FAIL: rista.exe not found")
        return 1

    payload, weights = build_synthetic_weights(seed=42)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        nnue_path = tmp / "test_v9.nnue"
        pack_v9_nnue(payload, nnue_path)

        # 1. Parity on multiple FENs (including mirrored king squares, both colors, incremental moves)
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 b - - 0 8",
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1",
        ]

        cmds = [f"setoption name EvalFile value {nnue_path}"]
        for fen in fens:
            cmds.extend([f"position fen {fen}", "eval"])
        # Incremental move sequence test (startpos after 6 plies)
        cmds.extend([
            "position startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
            "eval",
        ])

        out = run_uci(cmds, engine)
        if "V9 Deep Pairwise" not in out:
            print("FAIL: Engine did not report loading V9 Deep Pairwise")
            print(out)
            return 1

        eval_lines = [line for line in out.splitlines() if line.startswith("info string Eval:")]
        after_6_plies_fen = "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
        all_fens = fens + [after_6_plies_fen]
        assert len(eval_lines) == len(all_fens), f"Expected {len(all_fens)} evals, got {len(eval_lines)}"

        for idx, (fen, line) in enumerate(zip(all_fens, eval_lines)):
            cpp_val = int(line.split(":")[-1].strip())
            py_val = eval_v9_reference(fen, weights)
            diff = abs(cpp_val - py_val)
            print(f"[PARITY {idx}] C++={cpp_val} Py={py_val} diff={diff}")
            if diff > 1:
                print(f"FAIL: Parity mismatch > 1 cp on FEN {fen}")
                return 1

        # 2. CRC32 corruption test
        corrupt_path = tmp / "corrupt_v9.nnue"
        raw = bytearray(nnue_path.read_bytes())
        raw[-10] ^= 0xFF
        corrupt_path.write_bytes(bytes(raw))
        out_corrupt = run_uci([f"setoption name EvalFile value {corrupt_path}"], engine)
        if "CRC32 mismatch" not in out_corrupt:
            print("FAIL: Engine did not catch CRC32 corruption")
            print(out_corrupt)
            return 1
        print("[CRC32] Corruption properly rejected -> PASS")

        # 3. Bench NPS with V9 loaded
        out_bench = run_uci([f"setoption name EvalFile value {nnue_path}", "bench"], engine)
        for line in out_bench.splitlines():
            if any(k in line for k in ("Total time", "Nodes searched", "Nodes/second", "V9 Deep Pairwise")):
                print(f"[V9 BENCH] {line}")

    print("=== ALL NNUE V9 TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
