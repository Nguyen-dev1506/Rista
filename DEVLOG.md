# Rista Development Log (`DEVLOG.md`)

Engineering changelog, milestone benchmarks, and operational post-mortems for **Rista Chess Engine**, maintained to preserve institutional memory and prevent recurring regressions.

---

## 1. Version & Architecture Progression (`1.0` → `8.0`)

| Version / Branch | Date | Core Architecture & Changes | Verified Benchmarks / Elo |
| :--- | :--- | :--- | :--- |
| **Rista 1.0** (`1c7e386`) | `2026-07-08` | 10×12 mailbox (`int pieces[120]`), material + PST evaluation, fixed `depth = 5` search without UCI clock management. | Defeated Sunfish (~1,900–2,000 Elo). Later defeated by Rista 5.2 giving full Rook odds: `88.5%` (`+78 -1 =21`, `1+0.05`, 1t). |
| **Rista 3.8** (`v3.8-phase4-tuned`) | `2026-11` | 64-bit bitboards, Magic Bitboards, tuned Tapered HCE (MG/EG), `PawnEntry` hash table, insufficient-material draw detection (`KvK`, `KvKN`, `KNNvK`). | ~2,830+ Elo (HCE era). |
| **Rista 4.0 → 5.1** | `2026-12-02` → `12-17` | Transitioned to AVX2 SCReLU NNUE `(768*8 -> 512) x 2 -> 8`, Finny Table, Lazy SMP multithreading. | Cumulative `4.0 → 5.1` gain: **`+96.69 Elo`** (`+50.37` + `+22.96` + `+23.36`, `1+0.02`, 1t). Listed on **CCI P-Core**: STC `3202`, LTC `3371`, VLTC `3455`. |
| **Rista 5.2** (`main`) | `2026-12-18` | Patch 1 (`Early quiescence`, `+2.78 Elo`) + Patch 2 (`Low-time reserve <= 130 ms`, `+19.13 Elo`, `LOS 99.84%`); `uci_torture_test.py` `10/10`. | Defeated **Eleanor 4.1** (`+32.8 ± 15.5 Elo` over 1,000 games). |
| **Rista 6.0** (`main`, `v6.0`) | `2026-12-19` | Upgraded NNUE to **v5 `(768*8 -> 768) x 2 -> 8` SCReLU** (`9,463,312` bytes); trained on `1B` S2 positions (`200` superbatches) on Colab NVIDIA L4 (`~2.85M pos/sec`). | **PASS SPRT `[0, 10]`** vs `Rista 5.2`: **`+26.36 ± 13.56 Elo`** (`964` games: `277W-204L-483D`, `53.79%`, `LOS 99.99%`, `LLR +2.98`); `uci_torture_test.py` `10/10`. |
| **Rista 6.1** (`main`, `v6.1`) | `2026-12-20` | **NNUE Evaluation Scaling** (`src/eval.cpp`): drawish minor-piece pawnless endgame `/ 8`, pure Opposite-Colored Bishops (OCB) scaling (`128 + 16*min(8, pawn_diff) / 256`), gentle `npm` scaling (`(310 + npm) / 372`), and smooth 50-move rule tapering (`half_moves > 10`). | **`+4.22 ± 8.89 Elo`** vs `Rista 6.0` (`2,140` games: `536W-510L-1094D`, `50.61%`, `LOS 82.42%`, `LLR +0.35`, `Ptnml [21,277,464,271,37]`); `regression_gate.py` `7/7 PASSED`. |
| **Rista 7.0** (`main`, `v7.0`) | `2026-12-20` | **Stage 0–3 Search & TT Overhaul:** `bench` + cold `d7`, `half_moves=0` null-move fix, `int64_t` clock + `movetime` overhead, 1024-scaled LMR + `do_deeper`/`do_shallower`, lazy staged `MovePicker`, QSearch TT caching, 4-ply `cont_history`, capture malus, `[piece][to]` countermove, `minor`/`1-ply` `corr_hist` (excluding `Q_PROMO`), and TT `tt_pv`/age/50-move precision. | **H1 ACCEPTED SPRT `[0.00, 10.00]`** vs `Rista 6.1` (`1+0.02`, `1t`, `16MB`, `UHO_Lichess_4852_v1.epd`): **`+52.51 ± 18.95 Elo`** (`nElo +89.41 ± 31.75`, `460` games: `147W-78L-235D`, `57.50%`, `LOS 100.00%`, `LLR 2.95 (100.2%)`, `DrawRatio 45.22%`, `PairsRatio 2.71`, `Ptnml [3, 31, 104, 78, 14]`, `00:05:44`). |
| **Rista 8.0** (`main`, `v8.0`) | `2026-12-21` | **Speed, Density, Move Ordering & Node TM:** `accum_idx` zero-copy null-move + 8-ply refresh cutoff + 4-feature tiled Finny refresh; `go ponder`/`ponderhit` fix; auto `LTO=1` on Linux; `LineBB`/`BetweenBB` + pre-make `is_legal()`; 32-byte 3-slot `std::atomic_ref` TT cluster (`+50%` slots); 6-ply `cont_history`; continuous `nodesEffort`/`fallingEval`/`instability` Node Time Management; TT fallback legality guard. | **H1 ACCEPTED SPRT `[0.00, 10.00]`** vs `Rista 7.0` (`2+0.02`, `1t`, `16MB`, `UHO_Lichess_4852_v1.epd`): **`+21.38 ± 11.72 Elo`** (`nElo +37.75 ± 20.63`, `1,090` games: `300W-233L-557D`, `53.07%`, `LOS 99.98%`, `LLR 2.96 (100.4%)`, `DrawRatio 46.61%`, `PairsRatio 1.45`, `Ptnml [4, 115, 254, 154, 18]`, `00:16:00`); vs `Berserk 10` (`2+0.02`, `1t`, `16MB`): `-76.81 ± 25.38 Elo` (`262` games: `46W-103L-113D`, est. `~3500–3520` CCRL Blitz 1CPU); `regression_gate.py` `7/7 PASSED`. |

---

## 2. Operational Post-Mortems & Guardrails

1. **Branch Isolation & Statistical Rigor (No Small-Sample Merges):**
   - *Incident:* Early releases (`3.9 → 4.0`) relied on ~40-game sanity checks.
   - *Guardrail:* Never modify `main` directly for experimental changes. Develop on isolated branches (e.g., `rista-6-test`), pass `uci_torture_test.py` (`10/10`), and validate via `fastchess` SPRT (`UHO_Lichess_4852_v1.epd`, ~1,000+ games). Reject failing patches immediately (e.g., *5.2 Patch 3* stopped at 798 games, `-4.79 Elo`, `LLR -0.87`).

2. **`fastchess` Linux Build Target (`BINARY_PATH`):**
   - *Incident:* Building `Disservin/fastchess` with `make -C app BINARY_PATH=../../` failed at link time (`/usr/bin/ld: cannot open output file ../..//fastchess: Is a directory`).
   - *Guardrail:* Always build with `make -C app BINARY_PATH=../ -j$(nproc)`.

3. **Kaggle Notebook Stdout Buffering (`%%bash` vs. Python):**
   - *Incident:* Running long-lived builds and `fastchess` SPRT inside a `%%bash` cell caused Kaggle to buffer all stdout silently for 5+ minutes with zero live progress.
   - *Guardrail:* Always orchestrate Kaggle SPRT runs from a **pure Python cell** with `GIT_TERMINAL_PROMPT=0`, `print(..., flush=True)`, `subprocess.Popen(..., bufsize=1)`, and `-ratinginterval 4` (or `10`).

4. **Colab Checkpoint & `.nnue` Verification Before Teardown:**
   - *Incident:* During the 200-superbatch NNUE v5 training run, `bullet` wrote all 20 checkpoints (`rista_768_k8_b8-10..200/quantised.bin`), but automatic Drive `exports/` sync skipped them due to a `REQUIRED_CKPT_FILES` mismatch.
   - *Guardrail:* Always verify the quantized `.nnue` exports (`9,463,312` bytes) are present on Google Drive or downloaded locally **before** terminating the GPU runtime.

5. **NNUE Quantization & `EVAL_SCALE` Alignment:**
   - *Invariant:* `bullet` trains with `EVAL_SCALE = 400.0`, whereas C++ inference evaluates with `EVAL_SCALE = 100` (`QA = 255`, `QB = 64`). Never alter `EVAL_SCALE` in isolation without re-tuning all search margins (RFP, futility, aspiration windows).

6. **Synchronized C++ & NNUE Architecture Updates:**
   - *Guardrail:* Any change to hidden layer width or bucket layout must update `NNUE::HIDDEN_SIZE` (`src/nnue.h`), `RAW_NET_BYTES` / `.incbin` (`src/nnue.cpp`), and default `EvalFile` (`src/uci.cpp`) in lockstep.

7. **Verify Speed Optimizations Across Short & Cold-Cache Searches (`6.1A` Post-Mortem):**
   - *Incident:* `test-6.1a` (fused Finny refresh, 4× unrolled `update_perspective`, `_mm_prefetch`) verified **1,000/1,000 bit-exact** (`bestmove`, `score`, `nodes`, `pv`) vs `Rista 6.0` and showed `+10.5%` NPS on 16 deep `bench` positions, yet stalled at **`-0.90 ± 10.32 Elo`** over `1,540` games (`1+0.02`, `362W-366L-812D`, `LLR -0.83`). A 1,000-position `depth 7` timing harness (`500` cold + `500` sequential warm) revealed `6.1A` was actually **`-22.65%` to `-43.19%` slower** than `6.0` across short/cold-Finny searches, and `6.1B` vs `6.1A` also dragged (`-12.72 ± 24.89 Elo` at `246` games).
   - *Guardrail:* Never ship NNUE/SIMD micro-optimizations based solely on a single deep `bench` run. Always benchmark both deep searches **and** 1,000+ short/cold-cache positions (`depth 7`), and discard speed patches (`test-6.1a`) cleanly via `git cherry-pick` onto `main` when they regress real-world blitz NPS.


8. **NNUE V9 Deep Pairwise Post-Mortem (`archive/nnue-v9` @ `fbe49a0`, 2026-12-23):**
   - *Incident:* Trained a deep pairwise network `(768*8 -> 512)x2 -> Pairwise(256) -> 16 (SCReLU+CReLU -> 32) -> 32 -> 8` on 3 `test80-BT4` shards (`250` superbatches, `eval_scale=325.0`, `LinearWDL 0.25 -> 0.55`, `power_error 2.5`) on Colab A100. Although C++ SIMD/Python parity was `0` cp (`PARITY 0..4 diff=0`), weights were clean (`l1w` in `[-93, 73]`, `0%` saturation), and `go depth 10` on Pos 16 found the same bestmove (`f6h5`), the net failed hard vs `Rista 8.0`: **`-97.00 ± 34.85 Elo`** at `scale=189` (`158` games: `18W-61L-79D`, `LLR -1.73`) and **`-147.19 ± 41.63 Elo`** at `scale=100` (`100` games: `8W-48L-44D`). `bench` nodes exploded **`+88%`** (`3,000,235–3,029,157` vs `1,606,784` in `v5`), `Pos 16` depth 10 took `2.6x` longer (`86 ms` vs `33 ms`), and `K+P vs K` (`4k3/8/8/8/8/8/4P3/4K3 w - - 0 1`) evaluated to **`0 cp`**.
   - *Root Causes:* (a) Missing **`l0f` factoriser** (`768 -> FT`) across 8 king input buckets + 3-layer bucketed head starved rare/endgame buckets (`K+P vs K = 0 cp`); (b) **`512` FT Pairwise + `16->32->8` head** bottlenecked capacity while hurting CPU NPS on non-AVX-VNNI CPUs, causing severe search tree explosion (`1.86x` nodes); (c) **`eval_scale = 325.0` + `power_error(2.5)`** compressed `+1Q / +1P` ratio (`4.46x` vs `~6.1x–9x` normal), making linear `V9Scale` adjustment unfixable in C++.
   - *Guardrail / Fix for Future Attempts:* Always include an **`l0f` factoriser** with multi-bucket inputs, keep **`eval_scale ~ 400.0`** with piece-count rebalancing so endgame material ladders stay linear (`K+P vs K > 0`), prefer wider flat SCReLU (`768`+) unless AVX-VNNI / strong NPS parity is proven, and run an **early gate at SB 50–100** (Material Ladder, `K+P vs K`, and `bench` node count) before committing to 250 SB.
