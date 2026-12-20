# Rista Architecture (`Rista 7.0` / `NNUE v5`)

Rista is a C++20 UCI chess engine with Lazy SMP multithreading, an AVX2 SCReLU NNUE evaluation (`(768 * 8 -> 768)x2 -> 8` introduced in `Rista 6.0`, scaled in `Rista 6.1`, and paired with the `Rista 7.0` search/TT overhaul featuring 1024-scaled LMR, lazy staged `MovePicker`, QSearch TT, 4-ply continuation history, and `minor`/`1-ply` correction history), a fallback Hand-Crafted Evaluation (HCE), Polyglot opening book support, and Syzygy endgame tablebase probing via Fathom.

Build configuration is defined in `Makefile` (`g++ -O3 -Wall -Wextra -std=c++20 -march=native -pthread -Isrc`):
- `EMBED_NNUE=1` adds `-DEMBED_NNUE` (embeds `rista_768_k8_b8.nnue` into `.rdata`/`.rodata`).
- `TUNE=1` adds `-DTUNE_PARAMS` (exposes `TUNE_PARAM` / `TUNE_PARAM_CB` search constants as UCI spin options for SPSA tuning).

---

## 1. System Overview & Call-Flow Diagram

```mermaid
flowchart TD
    Main["main() (src/main.cpp)"] --> Init["Bitboards::init() / Magic::init() / Zobrist::init()"]
    Init --> UCI["UCI::loop() (src/uci.cpp)"]
    UCI -->|"init defaults"| InitSub["Search::init_LMR() / tb_init() / NNUE::init() / Book::init()"]
    UCI -->|"go ..."| StartSearch["Search::start_search() (src/search.cpp)"]

    StartSearch -->|"!infinite & own_book"| BookProbe["Book::get_move() (src/book.cpp)"]
    BookProbe -->|"hit"| BestMove["Output bestmove"]
    BookProbe -->|"miss"| RootTB["tb_probe_root() (src/fathom/tbprobe.cpp)"]

    StartSearch -->|"book miss"| RootTB
    RootTB -->|"TB hit (<= TB_LARGEST, no castling)"| BestMove
    RootTB -->|"miss"| SpawnSMP["Wake Lazy SMP Workers (ThreadData[0..N-1])"]

    SpawnSMP --> Worker["Search::run_worker() (iterative deepening loop)"]
    Worker -->|"aspiration windows"| Negamax["Search::negamax()"]

    Negamax -->|"depth <= 0"| QSearch["Search::quiescence()"]
    Negamax -->|"TT probe / store"| TT["TranspositionTable (src/tt.cpp)"]
    Negamax -->|"move ordering"| MovePicker["MovePicker (TT, captures/SEE, killers, counter, history)"]
    Negamax -->|"static eval"| Eval["Eval::evaluate() (src/eval.cpp)"]
    Negamax -->|"interior TB (tb_mutex if N>1)"| WDLProbe["tb_probe_wdl() (src/fathom/tbprobe.cpp)"]

    QSearch --> MovePicker
    QSearch --> TT
    QSearch --> Eval

    Eval -->|"NNUE enabled"| EnsureAcc["Board::ensure_accumulator() (src/board.cpp)"]
    EnsureAcc -->|"lazy delta / FinnyTable refresh"| NNUEEval["NNUE::evaluate() (src/nnue.cpp)"]
    Eval -->|"NNUE disabled"| HCE["HCE + PawnEntry cache (src/eval.cpp)"]
```

---

## 2. Module & File Map

### `src/` Core Engine

| File(s) | Role & Key Symbols |
| :--- | :--- |
| `src/main.cpp` | Entry point: initializes `Bitboards`, `Magic`, `Zobrist`, then enters `UCI::loop()`. |
| `src/types.h` | Core enums (`Color`, `PieceType`, `Piece`, `Square`, `CastleRight`), 16-bit `Move` & move flags (`QUIET`..`Q_PROMO_CAP`), `move_to_uci()`. |
| `src/bitboard.h`, `src/bitboard.cpp` | Bitboard masks, `popcount`, `lsb`, `pop_lsb`, precomputed knight/king/pawn attack tables (`Bitboards::init()`). |
| `src/magic.h`, `src/magic.cpp` | Magic bitboard sliding-piece attack tables (`Magic::get_bishop_attacks`, `get_rook_attacks`, `get_queen_attacks`). |
| `src/zobrist.h`, `src/zobrist.cpp` | Zobrist hash keys (`piece_keys`, `enpassant_keys`, `castle_keys`, `side_key`). |
| `src/board.h`, `src/board.cpp` | `Board` state (bitboards, `mailbox[64]`, incremental `hash_key`/`pawn_key`/`non_pawn_key[2]`, HCE `mg_val`/`eg_val`/`game_phase`), `make_move`/`unmake_move`, `make_null_move`/`unmake_null_move`, `ensure_accumulator()`, `copy_from()`. |
| `src/movegen.h`, `src/movegen.cpp` | `MoveList` (256-entry stack array), `MoveGen::generate_pseudo_legal()`, `MoveGen::generate_evasions()`. |
| `src/tt.h`, `src/tt.cpp` | Global `TranspositionTable TT`: 64-byte `TTCluster` (4-way bucket) of lock-free `TTEntry` (`key_xor_data` + `data` atomics), `probe()`, `probe_for_singular()`, `store()`, `probe_move()`. |
| `src/nnue.h`, `src/nnue.cpp` | AVX2 SCReLU NNUE (`(768 * 8 -> 768)x2 -> 8`, `9,463,312` bytes), `king_bucket_hm()`, `Accumulator`, `DirtyPiece`, `FinnyTable`, `refresh_perspective()`, `apply_dirty_perspective()`, `evaluate()`, optional `EMBED_NNUE`. |
| `src/eval.h`, `src/eval.cpp` | `Eval::evaluate()`: insufficient material draw checks, NNUE dispatch with endgame scaling (minor-piece pawnless `/8`, OCB scaling, `npm` scaling, smooth 50-move tapering), or tapered HCE with `PawnEntry` cache. |
| `src/search.h`, `src/search.cpp` | `Search::start_search()`, Lazy SMP pool (`ThreadData`, `worker_loop`, `run_worker`), `negamax()`, `quiescence()`, `MovePicker`, `see()`, `is_draw()`, `init_LMR()`, `perft()`. |
| `src/tune.h` | `TUNE_PARAM` / `TUNE_PARAM_CB` macros: `inline constexpr` in normal builds, UCI-exposed `Tune::Param` registry when `-DTUNE_PARAMS` is enabled. |
| `src/uci.h`, `src/uci.cpp` | `UCI::loop()`: UCI command loop (`uci`, `setoption`, `ucinewgame`, `position`, `go`, `stop`, `perft`, `eval`, `moves`, `d`, `quit`) and time management. |
| `src/book.h`, `src/book.cpp`, `src/book_keys.h` | Polyglot `.bin` opening book loader (`Book::init`, `compute_polyglot_hash`, `Book::get_move` with tournament weight filtering). |
| `src/fathom/` | Fathom Syzygy tablebase library (`tbconfig.h`, `tbcore.h`, `tbcore.cpp`, `tbprobe.h`, `tbprobe.cpp`). |

### `tools/` Training, Tuning & Testing

| File / Directory | Role |
| :--- | :--- |
| `tools/colab_bullet_train_v5.py` | Google Colab GPU training pipeline using `jw1912/bullet` (`(768 * 8 -> 768)x2 -> 8`, 1B S2 positions, 200 superbatches, `EVAL_SCALE = 400.0`, `QA = 255`, `QB = 64`), exporting `rista_768_k8_b8.nnue` (9,463,312 bytes). |
| `tools/colab_bullet_train_v4.py` | Previous Google Colab GPU training pipeline (`(768 * 8 -> 512)x2 -> 8`), exporting `rista_512_k8_b8.nnue` (6,308,880 bytes). |
| `tools/colab_spsa_tune.py` | SPSA parameter tuner driving `-DTUNE_PARAMS` UCI options via `fastchess` matches (`SPSA_ALPHA = 0.602`, `SPSA_GAMMA = 0.101`). |
| `tools/fastchess.exe`, `tools/fastchess-windows-x86-64/` | `fastchess` match runner binaries/assets used for SPRT verification and SPSA tuning. |
| `tools/mini_match.py`, `tools/mini_match_config.json` | Local match-running helper and configuration against reference engine binaries in `tools/`. |

---

## 3. State Ownership & Invariants

### Global / Shared State

- **`TT` (`src/tt.cpp`)**: Single global `TranspositionTable` shared across all SMP threads (default 16 MB, clamped `1..1024` MB in UCI). Uses lock-free `std::atomic<U64>` pairs (`data` and `key_xor_data`) so concurrent readers detect torn writes via `(kx ^ d) == key`.
- **`Search::time_over` & `Search::abort_allowed` (`src/search.cpp`)**: `alignas(64) std::atomic<bool>` flags coordinating search termination. `abort_allowed` is `false` until main thread reaches `d >= 2` so depth-1 never aborts without a move.
- **NNUE Weights & Constants (`src/nnue.h`, `src/nnue.cpp`)**: Static global arrays `l0w`, `l0b`, `l1w`, `l1b` and `g_generation` (incremented on load). Quantization/scaling constants: `QA = 255`, `QB = 64`, `EVAL_SCALE = 100`.
- **`Search::LMR[64][64]` (`src/search.cpp`)**: Shared reduction lookup table populated by `Search::init_LMR()`.
- **`Search::tb_mutex` & `tb_needs_lock` (`src/search.cpp`)**: Fathom's lazy tablebase loading is not thread-safe; when `num_threads > 1`, `tb_needs_lock = true` and `negamax()` locks `tb_mutex` around `tb_probe_wdl()`.

### Per-Thread State (`Search::ThreadData`, `alignas(64)`)

Each worker thread owns an isolated `ThreadData` instance in `thread_pool`:
- **`thread_board` (`Board`)**: Private board copy (`copy_from`) with its own `state_history`, `accum_history`, `dirty_history`, and `finny_table`.
- **Search Stacks**: `move_stack[130]`, `piece_stack[130]`, `eval_stack[130]`, `pv[128][128]`, `pv_len[128]`, `best_pv[128]`.
- **Move Ordering & Correction Histories**:
  - `history[2][64][64]`
  - `capture_history[12][64][6]`
  - `cont_history[12][64][12][64]`
  - `killer_moves[128][2]` and `countermove[64][64]`
  - `pawn_corr_hist[2][16384]` and `non_pawn_corr_hist[2][2][16384]`
- **HCE Cache**: `pawn_table` (`std::unique_ptr<Eval::PawnEntry[]>`, lazily allocated only when `!NNUE::is_enabled()`).
- **Node Counters**: `local_nodes` flushed periodically to `reported_nodes` (`std::atomic<uint64_t>`), summed by `get_total_nodes()`.

### Critical Invariants & Gotchas

1. **`Board::make_null_move()` vs `is_draw()` (`src/board.cpp`, `src/search.cpp`)**:
   `make_null_move()` increments `state_ply` and flips `side_to_move` / `hash_key` without resetting or incrementing `half_moves`. `is_draw()` scans backwards from `state_ply - 2` down to `max(0, state_ply - half_moves)` in steps of 2; because a null move flips parity without resetting `half_moves`, the repetition window can span across a null move (safe only because `unmake_null_move()` restores `half_moves` and `hash_key`, and null moves are never played at root).
2. **`NNUE::EVAL_SCALE = 100` vs Bullet `EVAL_SCALE = 400` (`src/nnue.h`, `tools/colab_bullet_train_v4.py`)**:
   Bullet trains the network with `EVAL_SCALE = 400.0`, while `NNUE::evaluate()` divides/scales with `EVAL_SCALE = 100` (`((sum / QA + l1b[bucket]) * EVAL_SCALE) / (QA * QB)`). Do not "align" these blindly without retuning all search margins (RFP, futility, aspiration, etc.), which are calibrated to Rista's `EVAL_SCALE = 100` centipawn scale.
3. **`Search::init_LMR()` & `TUNE_PARAM` (`src/tune.h`, `src/search.cpp`)**:
   `init_LMR(false)` is guarded by `lmr_initialized` and runs once at startup. Under `-DTUNE_PARAMS` (`make TUNE=1`), `LMR_BASE` and `LMR_DIV` use `TUNE_PARAM_CB` to call `Search::init_LMR(true)` whenever changed via `setoption`; otherwise `LMR` would stay stale during SPSA tuning.
4. **`Board::ensure_accumulator()` before `NNUE::evaluate()` (`src/board.cpp`, `src/eval.cpp`)**:
   `make_move()` only records `DirtyPiece` deltas and zeroes `accum_history[state_ply + 1].gen`. Callers **must** invoke `board.ensure_accumulator()` (as `Eval::evaluate()` does) before `NNUE::evaluate()` so lazy incremental updates or `FinnyTable` refreshes are materialized for the current `NNUE::current_generation()`.
5. **`TT::store()` Depth-0 Protection (`src/tt.cpp`)**:
   When `same_key` matches an existing entry with `e_depth > clamped_depth`, if `clamped_depth == 0` (quiescence search), `TT::store()` returns immediately without overwriting score, eval, move, or flags—protecting main-search entries from being polluted by qsearch writes.
6. **`Rista 5.2` Early `quiescence()` Dispatch (`src/search.cpp`)**:
   `negamax()` dispatches to `quiescence()` immediately after `td.pv_len[ply] = 0` when `depth <= 0`, avoiding duplicate `local_nodes++`, `is_in_check()`, `is_draw()`, and `TT.probe()` work at horizon nodes.
7. **`Rista 5.2` Low-Time Clock Allocation (`src/uci.cpp`)**:
   `reserve` is capped at `min(my_time / 4, max(20, my_time / 10)) + move_overhead` so low-time positions (`<= 130 ms`) with increment still use increment instead of collapsing to `1 ms`, and `movestogo <= 2` allows `soft_time` up to `available`.

---

## 4. Known Technical Debt & Lessons Learned (see `DEVLOG.md`)

- **Leftover backup file**: `src/nnue.cpp.orig` remains in `src/` and is not part of the build (`Makefile` only compiles `*.cpp`).
- **Dead `Search::nodes` global**: `Search::nodes` (`src/search.h`, `src/search.cpp`) is zeroed in `start_search()` but never incremented; live node counting uses `ThreadData::local_nodes` / `reported_nodes` via `get_total_nodes()`.
- **Missing `bench` command**: `src/uci.cpp` has no `bench` UCI command for deterministic node-count / NPS regression checks (only `perft` and `go nodes N` exist).
- **Avoid Repeating Operational Mistakes (details in `DEVLOG.md`)**:
  - **`fastchess` Linux build**: Always build with `make -C app BINARY_PATH=../` (never `BINARY_PATH=../../`, which fails at link time).
  - **Kaggle SPRT logging**: Never use `%%bash` for long-running SPRT cells (output is buffered); use a Python cell with `flush=True`, `GIT_TERMINAL_PROMPT=0`, and `-ratinginterval 4`.
  - **Colab checkpoint export**: Verify exported `.nnue` files exist on Drive (`quantised.bin[:9463312]`) *before* shutting down the GPU runtime (`REQUIRED_CKPT_FILES` in `colab_bullet_train_v5.py` needs alignment with `bullet`'s checkpoint layout).
  - **Release discipline**: Never merge onto `main` without `uci_torture_test.py` (`10/10`) and full SPRT verification on an isolated test branch.
