# Rista

Rista is a UCI chess engine written in C++20. I started working on it for fun because I love chess, and kept improving it step by step from a simple engine to NNUE and multi-threaded search.

## Features

- Bitboard board representation with magic bitboards, `LineBB`/`BetweenBB` pinners/blockers, and pre-make `is_legal()` legality checking
- Lazy SMP multi-threading with a persistent thread pool and `go ponder` / `ponderhit` UCI time management
- Principal Variation Search (PVS) with Null Move Pruning, 1024-scaled LMR, Futility Pruning, ProbCut, Singular Extensions, QSearch TT caching, and continuous `nodesEffort`/`fallingEval` Node Time Management
- Lazy staged move ordering (`MovePicker`) with 32-byte 3-slot `std::atomic_ref` Transposition Table (`tt_pv` replacement protection), Killer moves, Countermoves, 6-ply Continuation History, Capture History SEE + malus, and `minor`/`1-ply` Correction History
- AVX2 NNUE evaluation with `(768 * 8 -> 768) x 2 -> 8` SCReLU architecture, zero-copy `accum_idx` null-move, 4-feature tiled Finny refresh, mirrored king buckets, 8 material output buckets (`rista_768_k8_b8.nnue`), and endgame/material/50-move evaluation scaling, plus a classic HCE fallback
- Syzygy tablebase probing via Fathom

## Building

Requires a C++20 compiler with AVX2 support (such as `g++` via MinGW/MSYS2 or Linux).

Build with external NNUE (`rista_768_k8_b8.nnue` placed next to the executable):

```bash
make
```

Build a standalone executable with `rista_768_k8_b8.nnue` embedded inside:

```bash
make clean && make EMBED_NNUE=1
```

## UCI Options

- `Hash` (1 - 1024 MB, default `16`)
- `Threads` (1 - 128, default `1`)
- `Move Overhead` (0 - 1000 ms, default `30`)
- `Use NNUE` (default `true` when loaded)
- `EvalFile` (path to external `.nnue` file, default `rista_768_k8_b8.nnue`)
- `SyzygyPath` (path to Syzygy tablebases)
- `OwnBook` (default `true`)

## Credits

- [Bullet](https://github.com/jw1912/bullet) for NNUE training (`tools/colab_bullet_train_v5.py`)
- [linrock/bullet-training-data](https://huggingface.co/datasets/linrock/bullet-training-data) & Leela Chess Zero (Lc0) for the NNUE training dataset
- [Fathom](https://github.com/jdart1/Fathom) for Syzygy tablebase probing
- The Chess Programming Wiki, [Stockfish](https://github.com/official-stockfish/Stockfish), and the open-source chess engine community for inspiration and modern search/NNUE concepts
