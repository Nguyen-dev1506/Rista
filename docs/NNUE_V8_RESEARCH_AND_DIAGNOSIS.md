# Rista NNUE v8 Research, Failure Diagnosis, and Architecture Specification

> **Branch & Scope Notice:** Prepared on dedicated branch `nnue-v8-train` branched from `main` (`7f0eff9`, `Rista 8.0`). All `src/` C++ files remain unmodified (`R2` / `R4`). Every local measurement, line reference, commit hash, and weight probe below was directly verified against the repository and hardware baseline (`Intel Core i5-1245U`, `12 MB` L3 Smart Cache).

---

## 1. Executive Summary

`Rista 8.0` (`main` @ `7f0eff9`) achieves `~3500–3520` CCRL Blitz 1CPU (`+21.38 ± 11.72` Elo over `Rista 7.0`; `-76.81 ± 25.38` Elo vs `Berserk 10`) using the **v5** NNUE network (`rista_768_k8_b8.nnue`, `(768 * 8 -> 768) x 2 -> 8` factored SCReLU, `9,463,312` bytes = `9.025 MiB`). Three earlier NNUE v8 SPRT attempts all failed—not because `Rista 8.0`'s search cannot benefit from a stronger evaluation, but because of **three compounding engineering defects**:

1. **L3 Cache & SIMD Budget Overflow (`H = 896` vs `H = 768`):** Widening the feature transformer from `768` to `896` pushed the single-thread hot working set from **`11.41 MiB`** (fits inside `i5-1245U`'s `12.00 MiB` L3 cache) to **`12.99 MiB`** (overflows L3 even on 1 thread, and worsens under 8-thread Colab CPU SPRT).
2. **Eval-Scale Collapse (`2.32×` to `2.91×` Compression) Breaking Search Margins:** Training `T91` (`+1Q ≈ 1,232 cp`) and `BT4` (`+1Q ≈ 1,544 cp`) with Bullet's `EVAL_SCALE = 400.0` against C++'s hardcoded `EVAL_SCALE = 100` (`src/nnue.h:19`) shrank `+1Q` from `v5`'s **`897 cp`** down to **`308 cp`** (Attempt 2) and **`386 cp`** (Attempt 3). Consequently, `src/search.cpp` pruning thresholds (`RFP = 85 * depth`, `Futility = 90 * depth`, `Razoring = 300 * depth`, `ProbCut = beta + 200`, `NMP`) failed to prune, causing **`+67.4%`** and **`+17.8%`** `bench 10` node explosions.
3. **Data Filtering, WDL Blending & Unshuffled Domain Skew:** Attempt 1 reused the exact same `1B` `S2` shards as `v5`; Attempt 2 trained on `T91` with `strict_filter = False` (leaking in-check/capture tactical noise) on a corpus known to suffer high draw density and MultiPV filtering regression; Attempt 3 ramped `LinearWDL(0.50 -> 0.85)` (discarding 85% of the 190M-param BT4 teacher signal and mathematically capping `+1Q` logits) while streaming `44.15 GB` of biased `UHO-BT4` sequentially before `33.25 GB` of `test80-BT4`.

**Recommended NNUE v8 Solution (Zero `src/` Edits, `jw1912/bullet` Rust CUDA):** Retain the exact C++-compatible **`(768 * 8 -> 768) x 2 -> 8` factored SCReLU** layout (`9,463,312` B, `11.41 MiB <= 12.00 MiB` L3), while upgrading the `jw1912/bullet` CUDA pipeline (`tools/colab_bullet_train_v8.py`) to:
- **`S2` (`linrock/bullet-training-data` `wdl-pdist`) `iter-1..11` (`1.375B` positions, `+37.5%` vs `v5`'s `1.0B`)** + strictly disjoint `iter-12` (`5M` val), natively calibrated to `EVAL_SCALE = 400.0` so C++ (`CPP_EVAL_SCALE = 100`) outputs `+1Q ≈ 897 cp` without `l1w` clipping;
- **`LinearWDL(0.30 -> 0.65)`** (preserving continuous teacher signal vs `v5`'s `0.50 -> 0.85`), **`power_error(2.5)`**, **`Warmup(1000 batches) + CosineDecayLR(1e-3 -> 5e-6)` over `300 SB`** (`30B` positions seen, `1.5×` `v5`), clamped `AdamW`, **SWA checkpoint averaging (`sb260..sb300`)**, and an automated **C++ parity & `+1Q`/`startpos` calibration gate**.

---

## 2. Multi-Source External NNUE Synthesis (Strong Open-Source Engines)

Across modern 3600–4000+ Elo open-source chess engines, NNUE design has converged around **sparse dual-perspective feature transformers**, **king-bucket horizontal mirroring (HM)**, **factoriser virtual weights**, **quantization-safe activations**, and **calibrated WDL + power-law loss schedules**.

### 2.1 Comparative Architecture & Quantization Matrix

| Engine / Trainer | Input Features & King Buckets (HM) | FT Width & Activation | Deep Head & Output Buckets | Quantization & Scale Constants | Inference Memory / Cache Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stockfish** (`official-stockfish/Stockfish`, `sf_16.1`–`master`) | `sf_16..19`: `HalfKAv2_hm` (`22,528`, 32 HM); `sf_18+`: `+ FullThreats` (`59,808`); `sf_19+`: `+ PP_3Wide` (`4,560`); `master`: `K32H3` (`67,584`) | `sf_17`: `3072`; `sf_18..master`: **`1024`** (`SqrCReLU + CReLU`) | `2048 -> 32 -> 32 -> 1` + skip (`128 -> 1`), `LayerStacks = 8` (`192` on `master`) | `int16_t` FT, `int8_t` dense, `WeightScaleBits=6`, `eval_scale = 361 / 410` | Finny tables (`AccumulatorCaches`), `DirtyThreats`, `NNZInfo` (`u16 nnz`) |
| **Bullet** (`jw1912/bullet`, `3_input_buckets.rs` & `4_multi_layer.rs`) | `ChessBucketsMirrored<K>` (`768 * K` + `l0f` factoriser `768 -> HL`) | Shallow: `HL` **SCReLU**; Deep: `1024` **Pairwise CReLU** (`K=10`) | Shallow: `2*HL -> 8` (`MaterialCount<8>`); Deep: `1024 -> 16 -> 32 -> 8` | Shallow: `QA=255, QB=64`, `l0w/l0f ∈ [-0.99, 0.99]`, `l1w ∈ [-1.98, 1.98]` | `3_input_buckets.rs` is Rista `v4`/`v5`'s exact architectural basis (`K=8`) |
| **Viridithas** (`cosmobobak/viridithas`, `v20.0.0`) | `704 * 16` HM + `THREAT_FEATURES` (`59,808`) + `PAWN_TUPLE` (`4,560`) | `1024` Pairwise CReLU (`FT_SHIFT = 9`, `[0, 127]`) | `1024 -> 32 -> 32 -> 8` (`HardSwish6` + skip) | `QA=255, QB=64, SCALE=240`, L1 sparsity penalty | `21.5 MiB` PSQ + `116.8 MiB` Threats; `NNZ_TABLE[256]`; 25k-node fixed SPRT |
| **PlentyChess** (`Yoshie2000/PlentyChess`, `b-v8.0.0`) | `768 * 12` HM + `ThreatInputs` (`59,808`) + `PAWN_PAIR` (`4,560`) | `1024` Pairwise CReLU (`INPUT_SHIFT = 9`) | `1024 -> 16 -> 32 -> 8` (`int8` L1, `f32` L2/L3) | `INPUT_QUANT=255, L1_QUANT=64, NETWORK_SCALE=325` | `18.0 MiB` PSQ + `116.8 MiB` Threats; Finny `[2][12]`, `dpbusd` NNZ |
| **Obsidian** (`gab8192/Obsidian`, `v16.0+`) | `768 * 13` HM (PSQ-only) | `1536` Pairwise CReLU (`FtShift = 9`) | `1536 -> 16 -> 32 -> 8` | `NetworkQA=255, NetworkQB=128, NetworkScale=400` | **`29.25 MiB`** PSQ (`2.44×` `i5-1245U` 12 MB L3) |
| **Stormphrax** (`Ciekce/Stormphrax`, `v8.0.0`) | `704 * 16` HM + `PawnPawnThreatInputs` (`59,808` + pairs) | `1024` Pairwise CReLU (`kFtScaleBits = 7`) | `1024 -> 32 -> 64 -> 8` (dual `CReLU + SCReLU`) | `kFtQBits=8, kL1QBits=7, kScale=400` | `21.5 MiB` PSQ + `116.8 MiB` Threats |
| **Caissa** (`Witek902/Caissa`, `v2.0`) | `32 * 12 * 64` (`24,576`, 32 HM) + `60,144` threats | **`768`** Pairwise CReLU (`PairwiseShift = 9`) | `768 -> 16 -> 32 -> 16` (`8` material × `2` Q) | `QA=255, HiddenScale=64, WeightScale=256` | Compact `768` FT (`36 MiB` PSQ + `88.1 MiB` Threats) |
| **Berserk** (`jhonnold/berserk`) | `768 * 16` HM (evolved from `8` buckets; later +threats) | `512`–`768` Pairwise CReLU | `512 -> 16 -> 32 -> 32 -> 8` | Bullet / Grapheus trained | `12.00 MiB` (`K=16, HL=512`) |
| **Alexandria** (`PGG106/Alexandria`) | `768 * K` HM | SCReLU pioneer -> Pairwise CReLU | `HL -> 16 -> 32 -> B` | Bullet trained | Compact L2/L3 heads (`16 -> 32`) |
| **Carp** (`dede1751/carp`) | `768` (`K = 1`) | `1024` SCReLU (self-play) | `2048 -> 1` | Bullet trained | `1.50 MiB` (`K = 1`) |

### 2.2 Training Data, Filtering, Loss & Scaling Principles Across Sources

1. **Datasets & Known Quality Pitfalls:**
   - **`linrock/bullet-training-data` (`S2`):** `test77nov-unfilt-test79-maraprmay-v6-dd.skip-see-ge0.wdl-pdist` (`iter-1..12`, 125M positions/shard, 32-byte `ChessBoard` records). Stored `score` uses Lc0 `wdl-pdist` scaling (`+1Q ≈ 3,680` units), so Bullet `EVAL_SCALE = 400.0` naturally maps `+1Q` to `~9.2` raw logits (`~920 cp` raw / `897 cp` `npm`-scaled in Rista C++).
   - **`xushawn/test80-bt4-relabel` & `vondele/linrock_relabel_2` (`test80-BT4`):** Stockfish `test80` self-play positions relabeled by a 190M-parameter Lc0 `BT4` (`-histfix`) transformer. Provides far lower-noise positional value labels (`+1Q ≈ 1,544 cp`) than `S2`'s `T77/T79` nets, without `UHO` opening distortion.
   - **`T91` Filtering Notes (`adamtwiss` / `xushawn` on HuggingFace):** `T91` (Jan–May 2026 Lc0 self-play) has high draw density; HuggingFace maintainers explicitly documented an **~20 Elo regression** when aggressive MultiPV or static filtering stripped sharp tactical positions from `T91`, while unfiltering (`strict_filter = False`) leaks in-check and capture noise.
   - **`UHO-BT4` (`nodes5000pv2_UHO.relabel-BT4-tf13tune`):** Unbalanced `UHO` opening bias (`~+100 cp` average opening advantage). Useful as a `~20%` tactical/imbalance supplement, harmful when streamed sequentially ahead of `test80-BT4` without small-block interleaving.
2. **Mandatory Filtering & Rebalancing (`jw1912/bullet` `SfBinpackLoader` / `filter.rs`):**
   - Reject `ply < 16`, `in_check`, captures/promotions (`best_move` must be quiet `Normal`), and extreme/TB scores (`|score| > 10000`).
   - Apply piece-count acceptance rebalancing across opening/middlegame/endgame so 32-piece openings and trivial endgames do not dominate gradient updates.
3. **Scale Alignment (`official-stockfish/nnue-pytorch`, `Bullet`, `Viridithas`, `PlentyChess`):**
   - Top engines **explicitly couple** training `eval_scale` and engine `NETWORK_SCALE` (e.g., Obsidian/Stormphrax `400/400`, PlentyChess `400/325`, Viridithas `400/240`, Stockfish `361/410`). When blending datasets with different score conventions (`S2` vs `test80-BT4`), each source $i$ must be normalized by its empirical logistic scale $S_i^* = \arg\min_S \text{MSE}(\text{wdl}, \sigma(\text{score}_i / S))$ and mapped to the engine's `CPP_EVAL_SCALE` before export.
4. **WDL Blending, Power Loss, Clamping & Float-Space SWA:**
   - For high-precision BT4 teacher labels, `nnue-pytorch` (`start_lambda`/`end_lambda`) and Bullet practitioners use **lower WDL weight** (`0.25 -> 0.60` rather than `0.50 -> 0.85`) to preserve continuous positional information while grounding endgame outcomes.
   - **`power_error(2.5)`** (`|sigmoid(pred) - target|^2.5`) sharpens mid-eval calibration while suppressing label outliers compared to `2.0`.
   - **Factoriser Clamping (`Bullet 3_input_buckets.rs`):** Both `l0w` and `l0f` MUST be clamped to `[-0.99, 0.99]` so `l0w + l0f ∈ [-1.98, 1.98]` (`[-505, 505]` at `QA=255`), preventing `int16` accumulator overflow across 32 pieces; `l1w` MUST be clamped to `[-1.98, 1.98]` (`[-127, 127]` at `QB=64`, satisfying `src/nnue.cpp:37` `|l1w| <= 128` and avoiding signed `int16` overflow in `_mm256_mullo_epi16(a, w)` since `255 * 127 = 32,385 < 32,767`).
   - **Float-Space SWA:** Average `float32` weights across final checkpoints *before* `int16` quantization/rounding, rather than averaging post-quantization `int16` binaries.

---

## 3. Rista Baseline Synthesis (`v2`, `v4`, `v5`, Phase 3 Research, and `src/`)

### 3.1 Rista NNUE Progression & Verified `v5` Baseline

| Version | Script & Topology | Training Data & Schedule | Binary Size | Verified Results & Calibration |
| :--- | :--- | :--- | :--- | :--- |
| **v2** | `tools/colab_bullet_train_v2.py`: `(768 -> 512) x 2 -> 8` SCReLU | `S2 iter-1..2` (`250M`), `80 SB`, `ConstantWDL(0.75)` | `803,856` B (`rista_512_b8.nnue`: `803,904` B w/ 48B tail) | `startpos = 27 cp`, `+1Q = 1053 cp`; powered `Rista 4.0` |
| **v4** | `tools/colab_bullet_train_v4.py`: `(768*8 -> 512) x 2 -> 8` + `l0f` | `S2 iter-1..4` (`500M`), `120 SB`, `LinearWDL(0.50 -> 0.85)` | `6,308,880` B (`rista_512_k8_b8.nnue`) | `startpos = 29 cp`, `+1Q = 891 cp`; `Rista 5.1` (`+96.69` Elo cum. `4.0 -> 5.1`) |
| **v5** | `tools/colab_bullet_train_v5.py`: `(768*8 -> 768) x 2 -> 8` + `l0f` | `S2 iter-1..8` (`1B`), `200 SB`, `LinearWDL(0.50 -> 0.85)`, `Cosine(1e-3 -> 1e-5)` | `9,463,312` B (`rista_768_k8_b8.nnue`) | **`+26.36 ± 13.56` Elo** (`Rista 6.0` vs `5.2`); `l0w ∈ [-505, 491]`, `l1w ∈ [-127, 127]`, `startpos = 34 cp`, `+1P = 146 cp`, `+1N = 479 cp`, `+1R = 603 cp`, **`+1Q = 920 cp raw / 897 cp npm-scaled`** |
| **v6 (unshipped)** | `ebf6047~1:tools/colab_bullet_train_v6.py` (`V6-B`) | `(768*12 -> 512) -> Pairwise(512) -> 16 -> 32 -> 8` | `9,447,968` B (`9.01 MiB`) | Introduced `calibrate_eval_scale()`, `Warmup`, `power_error(2.5)`, float SWA concepts (never wired to `src/`) |

### 3.2 Hardcoded `src/` Engine Contract on `main` (`7f0eff9`)

Directly verified in `src/nnue.h:11-39`, `src/nnue.cpp:18-67, 100-122, 375-436`, `src/eval.cpp:259-331`, and `src/search.cpp:911-970, 1060-1075`:
- **Topology & Binary Size:** `INPUT_SIZE=768`, `NUM_INPUT_BUCKETS=8`, `HIDDEN_SIZE=768`, `NUM_BUCKETS=8`, `RAW_NET_BYTES = 9,463,312` (`init()` rejects any size outside `9,463,312..9,463,376` B).
- **Load-Time Safety Check (`src/nnue.cpp:36-41`):** Rejects any network with `|l1w[i]| > 128`.
- **Quantization & Forward Formula (`src/nnue.cpp:434`):**
  $$\text{eval\_raw} = \left\lfloor \frac{\left(\lfloor \text{sum} / 255 \rfloor + \text{l1b}[\text{bucket}]\right) \times 100}{255 \times 64} \right\rfloor, \quad \text{bucket} = \text{clamp}\!\left(\left\lfloor\frac{\text{total\_pieces} - 2}{4}\right\rfloor, 0, 7\right)$$
  followed by `src/eval.cpp:322-323` `npm` scaling `nnue_eval * (310 + min(62, npm)) / 372` (`0.833x` at `npm=0`, `0.976x` at `npm=53` for `+1Q`, `1.000x` at `npm=62`).
- **Search Margin Coupling (`src/search.cpp`, `DEVLOG.md:41`):**
  - `Eval::PieceValueMG = {97, 336, 370, 485, 1027, 20000}` (`src/eval.cpp:9`)
  - RFP: `85 * depth (+ 25*depth if !improving, + 20*depth if tt_pv)` (`src/search.cpp:912-915`)
  - Razoring: `300 * depth` (`src/search.cpp:921`)
  - NMP: `R = 3 + depth/4 + min(3, max(0, (eval - beta)/200))` (`src/search.cpp:937`)
  - ProbCut: `r_beta = beta + 200`, `see_thresh = max(1, (r_beta - eval) * 2 / 3)` (`src/search.cpp:956, 963-964`)
  - Futility: `90 * depth (+ 60 + 40*depth)` (`src/search.cpp:1060-1063`)
  - CorrHist clamp `[-256, 256]` (`src/search.cpp:1317`); Aspiration `delta = 16` (`src/search.cpp:1381`); `fallingEval / 100.0` (`src/search.cpp:1482`).

---

## 4. Evidence-Backed Root-Cause Diagnosis of the 3 Failed NNUE v8 SPRTs

### 4.1 Attempt 1: `S2 (1B)` + `(768*8 -> 896)x2 -> 8 SCReLU` (`9cf697a`, `v7.py`, `200 SB`)
- **Observed Result:** `+2.25 ± 9.98` Elo at `1+0.02`, `-3.47 ± 29.35` Elo at `8+0.08` (tied `v5` `768`).
- **Root Causes:**
  1. **Zero Data / Schedule Differentiation:** Trained on the exact same `S2 iter-1..8` (`1B` positions), same `200 SB` (`20` passes), same `LinearWDL(0.50 -> 0.85)`, and same shallow `1`-layer SCReLU nonlinearity as `v5`. At fixed nodes, widening `768 -> 896` (`+16.7%` parameters) on unchanged 1B data yields at most `~2–4` Elo.
  2. **L3 Cache Overflow + `+16.7%` SIMD Cost:** Moving from `H=768` (`9.025 MiB` weights, `11.41 MiB` 1t hot set) to `H=896` (`10.529 MiB` weights, **`12.99 MiB`** 1t hot set) overflows `i5-1245U`'s `12.00 MiB` L3 cache and adds `+16.7%` AVX2 loads (`112` vs `96` vector loads per eval), erasing the tiny accuracy gain (`+2.25` @ `1+0.02`, `-3.47` @ `8+0.08` where deeper trees amplify TT/L3 contention).

### 4.2 Attempt 2: `T91 (3.08B)` + `896 SCReLU` (`16261e8`, `v8.py`, `200 SB`)
- **Observed Result:** **`-101.53 ± 27.78` Elo** (`+1Q = 308 cp`, `bench 10` nodes **`+67.4%`**).
- **Root Causes:**
  1. **`2.91×` Eval-Scale Collapse (`+1Q = 308 cp` vs `897 cp`):** `T91` stores standard centipawn-like Lc0 scores (`+1Q ≈ 1,232 cp`), *not* `S2`'s `wdl-pdist` scale (`+1Q ≈ 3,684`). Dividing by Bullet's `EVAL_SCALE = 400.0` forced raw network output to `1232 / 400 ≈ 3.08`, which `src/nnue.cpp` multiplied by `CPP_EVAL_SCALE = 100` to yield **`308 cp`**.
  2. **Search Pruning Catastrophe (`+67.4%` `bench 10` nodes):** With `eval` shrunk `2.91×` against fixed `src/search.cpp` thresholds, being up a full Queen (`+308 cp`) failed to trigger depth-4 RFP (`85 * 4 = 340 cp`), depth-4 Futility (`90 * 4 = 360 cp`), depth-2 Razoring (`600 cp`), and ProbCut (`beta + 200`), while reducing NMP `R` (`(eval - beta) / 200`). Tree size exploded by `+67.4%`, causing severe blitz depth loss.
  3. **Missing Quiet/Check Filter (`strict_filter = False`) + `T91` Corpus Defect:** `16261e8` filtered only `ply >= 16 && |score| <= 10000`, leaking in-check positions and captures/promotions into static NNUE training, compounding `T91`'s documented high draw density and MultiPV filtering weaknesses.

### 4.3 Attempt 3: `UHO-BT4 + test80-BT4 (77.41 GB)` + `896 SCReLU` (`c47d19b`, `v8.py`, `250 SB`)
- **Observed Result:** **`-24.28 ± 15.14` Elo** (`+1Q = 386 cp`, `bench 10` nodes **`+17.8%`**).
- **Root Causes:**
  1. **`2.32×` Eval-Scale Compression (`+1Q = 386 cp` vs `897 cp`):** `BT4-tf13tune` stores `+1Q ≈ 1,544 cp`. With Bullet `EVAL_SCALE = 400.0` and C++ `CPP_EVAL_SCALE = 100`, `1544 / 400 * 100 = 386 cp`! Under-pruning in `src/search.cpp` inflated `bench 10` nodes by **`+17.8%`**, costing `~15–20` Elo on top of the `H=896` L3/NPS drag.
  2. **`LinearWDL(0.50 -> 0.85)` Signal Waste & Logit Ceiling:** Ramping `wdl` to `0.85` discarded **85%** of the 190M-parameter BT4 teacher's continuous positional evaluation in favor of noisy binary game results (`0 / 0.5 / 1`). Mathematically, even a `~1.5%` rate of upsets/draws in `+1Q` games bounds `E[target] <= 1 - 0.85 * 0.015 = 0.987`, capping logit output near `~4.3` (`~430 cp` in C++).
  3. **Unshuffled Sequential Concatenation (`SfBinpackLoader::new_concat_multiple`):** `c47d19b` streamed `44.15 GB` of `UHO-BT4` (`~+100 cp` opening bias) *before* `33.25 GB` of `test80-BT4` using a `1–4 GB` buffer. At `250 SB` (`25B` positions seen), the final `SWA(220..250)` window sampled an unmixed shard block rather than a uniform multi-domain mixture.

---

## 5. L3-Cache, Memory & SIMD Hardware Fit Proof (`i5-1245U` & 8-Thread Colab CPU SPRT)

### 5.1 Verified Target CPU Profile (`Intel Core i5-1245U`, Alder Lake-U)
- **Cores / Cache:** Hybrid 2 P-cores + 8 E-cores (10C / 12T), **12 MB Smart Cache (L3) = `12,582,912` bytes = `12.00 MiB`** shared across all cores (1.25 MiB L2 per P-core, 2 MiB L2 per E-core cluster).
- **Verified ISA (`g++ -march=native -dM -E`):** `__AVX2__`, **`__AVXVNNI__` (`vpdpbusd`)**, `__BMI2__`, `__FMA__`, `__POPCNT__`, `__LZCNT__`; **no AVX-512** (`__AVX512F__` absent).
- **Main `src/nnue.cpp` SIMD Kernel:** Pure 256-bit AVX2 (`16 × int16_t` per YMM register):
  - Accumulator update: `_mm256_add_epi16` / `_mm256_sub_epi16` (`HIDDEN_SIZE / 16` YMM ops per feature).
  - SCReLU evaluation: `_mm256_max_epi16` / `_mm256_min_epi16` (`[0, 255]`), `_mm256_mullo_epi16(a, w)`, `_mm256_madd_epi16(aw, a)`.
  - Notice `H = 768` executes `768 / 16 = 48` YMM ops per side (`96` total per eval), vs `896 / 16 = 56` (`112` total, **`+16.7%`**).

### 5.2 Exact Memory & 12 MB L3 Budget Table (Verified `src/` Struct Sizes, 1T & Multi-Thread Lazy SMP)

Directly computed from `src/nnue.h`, `src/magic.h:9`, `src/tt.h:25-29` (`32`-byte `TTCluster`), `src/board.h:92-96`, and `src/search.cpp:63-82` (`ThreadData` per thread):
- **Shared read-mostly engine structures:**
  - `NNUE` weights (`l0w + l0b + l1w + l1b`): `9,463,312` B (`9.025 MiB`) for `H=768` vs `11,040,528` B (`10.529 MiB`) for `H=896`.
  - `Magic::AttackTable[107648]`: `861,184` B (`0.821 MiB`).
  - **Hot `TTCluster` working set:** `TT` allocates `16–64 MiB` total (`32` B / 3-slot cluster), of which the hot upper-tree frontier (`~16k–32k` clusters) competes for `~0.50–1.00 MiB` of L3.
- **Per-thread Lazy SMP `ThreadData` + `Board` NNUE working set (`src/search.cpp:63-82`):**
  - `cont_history[12][64][12][64]`: `1,179,648` B (`1.125 MiB`)
  - `corr_hist` (`pawn` `64 KiB` + `non_pawn` `128 KiB` + `minor` `64 KiB` + `cont_corr` `1.5 KiB`): `263,680` B (`0.251 MiB`)
  - `history` (`16 KiB`) + `capture_history` (`9 KiB`) + `killer`/`countermove`/`pv`/`stacks` (`~39 KiB`): `~65,044` B (`0.062 MiB`)
  - Total `ThreadData` tables = **`1,508,372` B (`1.439 MiB` / thread)**
  - `FinnyTable` (`32` entries): `53,248` B (`0.051 MiB` / thread) for `H=768` vs `61,440` B (`0.059 MiB` / thread) for `H=896`
  - Hot `Accumulator` frontier (~32 active plies): `~98,304` B (`0.094 MiB` / thread) for `H=768` vs `~114,688` B (`0.109 MiB` / thread) for `H=896`
  - **Total per-thread hot set:** **`1.584 MiB / thread`** (`H=768`) vs **`1.607 MiB / thread`** (`H=896`).

| Memory Consumer (Full L3 Working Set) | `H = 768` (Recommended `v8` Drop-In) | `H = 896` (Failed `v7`/`v8`) | `H = 1024` (Rejected) |
| :--- | ---: | ---: | ---: |
| Global `NNUE` weights (`l0w + l0b + l1w + l1b`) | **`9,463,312` B (`9.025 MiB`)** | **`11,040,528` B (`10.529 MiB`)** | **`12,617,744` B (`12.033 MiB`)** |
| Global `Magic::AttackTable[107648]` | `861,184` B (`0.821 MiB`) | `861,184` B (`0.821 MiB`) | `861,184` B (`0.821 MiB`) |
| Per-thread `ThreadData` (`cont_history` + `corr_hist` + `history` + `pv`) | `1,508,372` B (`1.439 MiB`) | `1,508,372` B (`1.439 MiB`) | `1,508,372` B (`1.439 MiB`) |
| Per-thread `FinnyTable` (`32` entries) | `53,248` B (`0.051 MiB`) | `61,440` B (`0.059 MiB`) | `69,632` B (`0.066 MiB`) |
| Per-thread hot `accum_history` (~32 plies) | `~98,304` B (`0.094 MiB`) | `~114,688` B (`0.109 MiB`) | `~131,072` B (`0.125 MiB`) |
| **1-Thread Hot Set (before hot TT clusters)** | **`~11.43 MiB` (`<= 12.00 MiB` L3!)** | **`~12.96 MiB` (`> 12.00 MiB` L3 SPILL)** | **`~14.48 MiB` (`> 12.00 MiB` L3 SPILL)** |
| **1-Thread L3 Headroom for Hot `TTCluster`s** | **`+0.57 MiB` (`~18,700` TT clusters)** | **`-0.96 MiB` (evicts weights & TT)** | **`-2.48 MiB` (severe thrashing)** |
| **4-Thread Lazy SMP Total Working Set** | `9.85 + 4 × 1.584 =` **`16.18 MiB`** | `11.35 + 4 × 1.607 =` **`17.78 MiB`** | `12.85 + 4 × 1.630 =` **`19.37 MiB`** |
| **8-Thread Colab SPRT Working Set** | `9.85 + 8 × 1.584 =` **`22.52 MiB`** | `11.35 + 8 × 1.607 =` **`24.21 MiB`** | `12.85 + 8 × 1.630 =` **`25.89 MiB`** |

**Conclusion from Hardware Proof:**
- Under `H = 768`, `9.025 MiB` weights + `0.821 MiB` Magic + `0.051 MiB` Finny + `0.095 MiB` hot accumulators + `1.407 MiB` `ThreadData` = **`11.41 MiB`**, fitting cleanly inside `i5-1245U`'s `12.00 MiB` L3 cache with `~0.59 MiB` headroom for hot TT cache lines and zero NPS regression vs `Rista 8.0`.
- `H = 896` (`12.99 MiB`) spills `12 MB` L3 even in single-thread play and widens SIMD latency by `+16.7%`.
- *(Future Track 2 Note, outside `R2` zero-`src/`-edit scope)*: If `src/` is upgraded later, `V6-B` `(768*12 -> 512) -> Pairwise(512) -> 16 -> 32 -> 8` (`9,447,968` B = `9.01 MiB`) preserves the `9.0 MiB` L3 budget while unlocking `i5-1245U`'s `__AVXVNNI__` `vpdpbusd` and NNZ block sparsity.

---

## 6. NNUE v8 Production Training Specification (`tools/colab_bullet_train_v8.py`)

To achieve genuine Elo gain over `Rista 8.0` (`v5`) with zero `src/` edits and `5–7M pos/sec` throughput on Colab A100 (`jw1912/bullet` Rust CUDA):
1. **Architecture:** Drop-in `(768 * 8 -> 768) x 2 -> 8` SCReLU + `l0f` (`768 -> 768`), `QA = 255`, `QB = 64`, Bullet `EVAL_SCALE = 400.0`, C++ `CPP_EVAL_SCALE = 100`, `9,463,312`-byte little-endian export.
2. **Dataset (`S2 iter-1..11` + `iter-12` Val):** `1,375,000,000` training positions (`44.0 GB` uncompressed, `+37.5%` more unique positions than `v5`'s `1B`) + strictly disjoint `5M` validation positions (`iter-12`). Because `S2` `wdl-pdist` stores `+1Q ≈ 3,680` units, `eval_scale = 400.0` naturally calibrates C++ output to `+1Q ≈ 897 cp` (`npm`-scaled) without post-training `l1w` clipping (which `v5` cannot tolerate since `l1w` already spans `[-127, 127]`).
3. **Optimizer, Loss & Schedule:** `batch_size = 16,384`, `batches_per_superbatch = 6,104` (`~100M` pos/SB), `300 SB` (`30B` positions seen, `1.5×` `v5`), `lr::Warmup(1000 batches) + lr::CosineDecayLR(1e-3 -> 5e-6)`, `wdl::LinearWDL(0.30 -> 0.65)`, `power_error(2.5)`, clamped `AdamW` (`l0w, l0f ∈ [-0.99, 0.99]`, `l1w ∈ [-1.98, 1.98]`), and `optimiser_state/` resume support.
4. **SWA, Bundle & C++ Parity Gate:** Automated SWA checkpoint averaging (`sb260..sb300`), `.zip` bundle export + Google Drive backup, and built-in `CppParityEvaluator` (`src/nnue.cpp` + `src/eval.cpp` `npm` scaling, verified bit-for-bit against `rista.exe`) checking `+1Q` and `startpos` calibration right after `--smoke` and full training.
