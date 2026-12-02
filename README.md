# Rista

Rista is a UCI chess engine written in C++20. I started working on it for fun because I love chess, and kept improving it step by step from a simple engine to NNUE and multi-threaded search.

## Features

- Bitboard board representation with magic bitboards
- Lazy SMP multi-threading with a persistent thread pool
- Principal Variation Search (PVS) with Null Move Pruning, LMR, Futility Pruning, ProbCut, and Singular Extensions
- Staged move ordering with 4-way atomic Transposition Table, Killer moves, History, and Correction History
- AVX2 NNUE evaluation with `(768 -> 512) x 2 -> 8` SCReLU architecture and 8 material output buckets (`rista_512_b8.nnue`), plus a classic HCE fallback
- Syzygy tablebase probing via Fathom

## Building

Requires a C++20 compiler with AVX2 support (such as `g++` via MinGW/MSYS2 or Linux).

Build with external NNUE (`rista_512_b8.nnue` placed next to the executable):

```bash
make
```

Build a standalone executable with `rista_512_b8.nnue` embedded inside:

```bash
make clean && make EMBED_NNUE=1
```

## UCI Options

- `Hash` (1 - 1024 MB, default `16`)
- `Threads` (1 - 128, default `1`)
- `Move Overhead` (0 - 1000 ms, default `30`)
- `Use NNUE` (default `true` when loaded)
- `EvalFile` (path to external `.nnue` file, default `rista_512_b8.nnue`)
- `SyzygyPath` (path to Syzygy tablebases)
- `OwnBook` (default `true`)

## Credits

- [Bullet](https://github.com/jw1912/bullet) for NNUE training (`tools/colab_bullet_train_v2.py`)
- [linrock/bullet-training-data](https://huggingface.co/datasets/linrock/bullet-training-data) & Leela Chess Zero (Lc0) for the NNUE training dataset
- [Stockfish Team](https://github.com/official-stockfish/Stockfish) for `nnue-pytorch`, modern NNUE research, and inspiration
- [Fathom](https://github.com/jdart1/Fathom) for Syzygy tablebase probing
- The Chess Programming Wiki and open-source chess engine community
