# QNN Large Financial Datasets Evaluation Plan

Date: 2026-12-01
Branch: `qnn-financial-eval` (based on `qnn-eval-expansion` @ `744276c92`)

## Goal

Evaluate `glades::NNetwork::TYPE_QNN` against strictly optimizer-matched and parameter/width-matched `TYPE_DFF` and domain-standard statistical baselines on the large 1-minute financial candlestick datasets copied from `ardiem` (`database/`), replacing the toy single-bar Dow Jones price-level test with stationary, leak-free, walk-forward financial benchmarks.

This program must answer four concrete questions with neutral, reproducible evidence:

1. **Inductive bias vs. optimizer parity:** When both `TYPE_QNN` and `TYPE_DFF` run with identical `ADAMW` (and matched `SGD_MOMENTUM`) on stationary OHLC and cross-asset tuples, does Hamilton-product weight sharing improve out-of-sample financial accuracy, calibration, or structural bar validity?
2. **Coupling source:** Does any QNN advantage come from non-commutative Hamilton algebra specifically (verified via channel-permutation controls), or from parameter count / regularization alone?
3. **Architecture & scale:** How do dense QNNs (`LAYER_STANDARD` + `ACT_SPLIT` / `ACT_POLAR_TANH`), quaternion attention (`tokenCount = L`, `attentionBlocks`), low-rank Hamilton layers (`lowRank`), and `LAYER_SO3_EQUIVARIANT` (negative control) compare against `TYPE_DFF` across 10k–890k bars on CPU and CUDA (`cuda/gpu_qnn.cu`)?
4. **Domain reality:** On high-SNR volatility/range forecasting, coupled 4-channel next-bar forecasting, and low-SNR forward returns, where does `TYPE_QNN` beat, tie, or lose to `TYPE_DFF`, Ridge, and HAR-RV?

## Local Datasets (Copied from `ardiem`)

Primary dataset root: `database/` in `glades-ml` (gitignored, per-day CSV files named `M-D-YYYY` with schema `timestamp,open,close,high,low,volume,numinaggwindow,vw` — note **`close` precedes `high` and `low`**).

Audited inventory on 2026-12-01:

| Symbol | Path | Files (Non-Empty) | Unique 1m Bars | Date Range (UTC) | Bars/Day Median | Quality Notes |
|---|---|---:|---:|---|---:|---|
| `Crypto-BTCUSD` | `database/Crypto-BTCUSD` | 2,358 (2,297) | 889,645 | 2017-01-01 .. 2023-04-24 | 391 | 48 dup timestamps, 3,906 zero-vol bars, 0 bad OHLC |
| `SPY` | `database/SPY` | 1,838 (1,265) | 492,937 | 2019-11-07 .. 2024-11-15 | 391 | 13 dup timestamps, 0 zero-vol, 0 bad OHLC |
| `TSLA` | `database/TSLA` | 566 (391) | 152,341 | 2020-11-09 .. 2022-05-27 | 391 | 0 dups, 0 zero-vol, 0 bad OHLC |
| `XOM` | `database/XOM` | 566 (391) | 152,147 | 2020-11-09 .. 2022-05-27 | 390 | 9 dups, 9 zero-vol, 0 bad OHLC |
| `VXX` | `database/VXX` | 471 (325) | 126,210 | 2021-01-11 .. 2022-04-25 | 391 | 116 dups, 4 zero-vol, 0 bad OHLC |
| **Total (`glades-ml/database/`)** | — | **5,799 (4,669)** | **1,813,280** | **2017-01-01 .. 2024-11-15** | — | All prices strictly positive; zero OHLC ordering violations |

Cross-asset exact 1-minute timestamp intersections:

- `SPY ∩ TSLA ∩ XOM`: **152,139** aligned 1m bars (`2020-11-09 .. 2022-05-27`)
- `SPY ∩ TSLA ∩ XOM ∩ VXX`: **126,047** aligned 1m bars (`2021-01-11 .. 2022-04-25`) — natural **4-asset cross-sectional quaternion** (broad index + high-beta growth + energy/value + volatility ETN)
- `All 5` (`+ Crypto-BTCUSD`): **122,101** aligned 1m bars

Optional sibling extension (same schema in `/home/robert/dev/Gattic/database/`, selectable via `--extra-data-root` if desired in Phase 3+):

- `Crypto-ETHUSD`: 440,145 bars (`2021-08-10 .. 2024-09-24`)
- `Crypto-ETHBTC`: 220,364 bars (`2020-10-25 .. 2022-05-13`) — enables a triangular crypto 4-tuple `(BTCUSD, ETHUSD, ETHBTC, tri_residual)`.

### Critical Data-Hygiene Rules

1. **Session boundaries (`~391` bars/day):** Even `Crypto-BTCUSD` is stored as regular-trading-hours daily slices (median 391 bars/day), so day transitions have large `dt >> 60,000 ms` gaps. Multi-bar lookback windows and forward target horizons **must not cross session gaps** unless explicitly operating on resampled multi-day/daily bars.
2. **Deduplication & ordering:** Sort strictly by `timestamp` ascending and deduplicate identical timestamps (keeping the last valid record per timestamp) before window construction.
3. **Column order:** Always parse by CSV header name (`timestamp, open, close, high, low, volume, numinaggwindow, vw`), never hard-coded positional assumptions of `O,H,L,C`.
4. **Resampled horizons from 1m base:** In addition to native 1m bars, build clean intra-session resampled bars (`5m`, `15m`) by aggregating contiguous 1m blocks (`open = first`, `high = max`, `low = min`, `close = last`, `volume = sum`, `trades = sum`, `vw = sum(vw*vol)/sum(vol)`), discarding partial boundary buckets.

## Deliverables

### Engine (`Backend/Machine Learning/`)

| ID | Deliverable | Scope |
|---|---|---|
| **E0** | `OptimizerConfig::ADAMW` for `TYPE_DFF` | Add decoupled AdamW state (`mW`, `vW2`, `mBias`, `vBias`, `optimizerStep`) to `TensorDFFState` in `Backend/Machine Learning/Networks/network.h`, initialize/reset in `network.cpp`, and implement the `OptimizerConfig::ADAMW` update branch in `Backend/Machine Learning/Networks/sgd_dff.cpp` matching `sgd_qnn.cpp` semantics (`adamBeta1`, `adamBeta2`, `adamEps`, `adamBiasCorrection`, decoupled `wd2`). Keep C++98 compliance. |
| **E1** | Unit tests for `TYPE_DFF` `ADAMW` | Add deterministic convergence, decoupled weight-decay, bias-correction, and numerical-stability assertions in `unit-tests/Backend/Machine Learning/nn-test.cpp` (or `qnn-ext-test.cpp`) so optimizer parity between `TYPE_DFF` and `TYPE_QNN` is verified before benchmarking. |
| **E2** | Flat binary financial loader | Add a fast binary float32 reader (`scripts/benchqnneval/fin_binary.h`) consumed by `tasks_financial.cpp` so 100k–890k-row datasets load in milliseconds without `shmea::GTable` per-cell allocation overhead. |

### Data Pipeline (`scripts/benchqnneval/` -> `artifacts/qnn-datasets/financial/`)

| ID | Deliverable | Scope |
|---|---|---|
| **D0** | `prep_financial.py` | Stdlib-only Python script reading `database/{Crypto-BTCUSD,SPY,TSLA,VXX,XOM}`, deduplicating/sorting, enforcing session-boundary rules, computing stationary quaternion features + targets + purged walk-forward fold indices, and writing compact binary `.bin` + JSON metadata manifests into `artifacts/qnn-datasets/financial/`. |
| **D1** | Data-integrity gate | Automated verification run by `prep_financial.py`: zero NaN/Inf, strict monotonic timestamps per session, zero OHLC ordering violations, zero timestamp overlap between train/val/test, purge gap `>= horizon`, and exact statistical baseline reference scores (Persistence, Ridge, HAR-RV) saved in the manifest. |

### Benchmark Tasks (`scripts/benchqnneval/tasks_financial.cpp`, group `financial`)

| ID | Task Name | Dataset & Cadence | Lookback / Packing | Target & Readout | Primary Metric |
|---|---|---|---|---|---|
| **F1** | `fin_spy_vol` | `SPY` (5m bars, ~98k bars; 5yr 2019–2024) | `L = 12` bars (1h history) -> 12 quats (`PACK_GROUPS_OF_4`) | Next-12-bar (1h) log realized volatility (`READOUT_REAL_PART`) | OOS RMSE + QLIKE + $R^2_{\text{OOS}}$ |
| **F2** | `fin_btc_vol` | `Crypto-BTCUSD` (5m bars, ~175k bars; 6.3yr 2017–2023) | `L = 12` bars -> 12 quats (`PACK_GROUPS_OF_4`) | Next-12-bar log realized volatility (`READOUT_REAL_PART`) | OOS RMSE + QLIKE + $R^2_{\text{OOS}}$ |
| **F3** | `fin_spy_ohlc4` | `SPY` (5m bars, ~98k bars) | `L = 8` bars -> 8 quats (`PACK_GROUPS_OF_4`) | Next-bar stationary `(r_O, r_H, r_L, r_C)` (`READOUT_SPLIT_COMPONENTS`, 1 output quat) | 4D OOS RMSE + bar structural validity rate (`L <= O,C <= H`) |
| **F4** | `fin_btc_ohlc4` | `Crypto-BTCUSD` (1m full scale ~880k bars, and 5m ~175k bars) | `L = 8` bars -> 8 quats (`PACK_GROUPS_OF_4`) | Next-bar stationary `(r_O, r_H, r_L, r_C)` (`READOUT_SPLIT_COMPONENTS`) | 4D OOS RMSE + bar structural validity rate + throughput scaling |
| **F5** | `fin_xasset4_ret` | Aligned `(SPY, TSLA, XOM, VXX)` (5m bars ~25k / 1m bars ~125k, 2021–2022) | `L = 8` synchronized 4-asset return quats `(r_SPY, r_TSLA, r_XOM, r_VXX)` | Next-horizon 4-asset forward log-returns (`READOUT_SPLIT_COMPONENTS`) | Mean Pearson IC, Spearman Rank IC, OOS RMSE, directional accuracy |
| **F6** | `fin_xasset4_vol` | Aligned `(SPY, TSLA, XOM, VXX)` (5m / 1m) | `L = 8` synchronized 4-asset Parkinson-range quats | Next-horizon 4-asset realized volatility vector (`READOUT_SPLIT_COMPONENTS`) | 4D OOS RMSE + QLIKE + $R^2_{\text{OOS}}$ |
| **F7** | `fin_btc_scale` | `Crypto-BTCUSD` 1m (`N = 10k, 50k, 200k, 800k` prefix subsets) | `L = 8` bars, widths `16 / 32 / 64` quats vs. matched DFF | Next-bar OHLC4 + throughput/memory profiling (CPU vs. CUDA `gpu_qnn.cu`) | Samples/sec, wall-clock, peak RSS/VRAM, OOS RMSE |

## Stationary Quaternion Feature Encodings

All inputs are constructed strictly from past/current bars ($s \le t$) and standardized using training-fold statistics only, with feature winsorization at $\pm 5\sigma$ computed on the training fold:

1. **Single-asset bar quaternion (`E1`, 1 quat per bar):**
   $$q_t = \bigl(\ln(C_t / C_{t-1}),\ \ln(O_t / C_{t-1}),\ \ln(H_t / O_t),\ \ln(L_t / O_t)\bigr)$$
   *(Optional micro-volume second quaternion `E1b` for ablation: `(ln(vw_t / C_t), z_log_vol_t, z_log_trades_t, (2 C_t - H_t - L_t) / (H_t - L_t + eps))`, giving 2 quats/bar.)*
2. **Cross-asset synchronized quaternion (`E2`, 1 quat per timestamp):**
   - Returns: $q_t = (r_{t,\text{SPY}},\ r_{t,\text{TSLA}},\ r_{t,\text{XOM}},\ r_{t,\text{VXX}})$
   - Log-ranges: $q_t = (\text{rng}_{t,\text{SPY}},\ \text{rng}_{t,\text{TSLA}},\ \text{rng}_{t,\text{XOM}},\ \text{rng}_{t,\text{VXX}})$ where $\text{rng} = \ln(H/L)$.
3. **Channel-permutation ablation (mandatory scientific control):**
   On F1 (`fin_spy_vol`), F3 (`fin_spy_ohlc4`), and F5 (`fin_xasset4_ret`), run two deterministic lane permutations of `(r, i, j, k)` (e.g., swapping `r <-> i` and cyclic shift `(i, j, k, r)`) to test whether Hamilton product asymmetry contributes beyond parameter sharing.

## Validation & Experimental Protocol

1. **Purged walk-forward splits (no lookahead, no test-set tuning):**
   - 5 chronological expanding-window folds per dataset (`fold 0..4`), each split into `train | purge (>= h bars) | val | purge (>= h bars) | test`.
   - Hyperparameter selection (`lr`, `wd2`, `batch`, width) happens **exclusively on `val`** during Phase 2 pilot runs. Test folds remain untouched until Phase 3 locked runs.
2. **Model comparison matrix (every task):**
   - **Statistical baselines:** Naive persistence / zero, Ridge regression (L2 tuned on `val`), and **HAR-RV** (1-bar / 12-bar / 78-bar intra-day volatility lags) on volatility tasks.
   - **`TYPE_DFF` baselines (parameter-matched and width-matched):**
     - `DFF [param=]` (`ADAMW`, `SGD+M`)
     - `DFF [width=]` (`ADAMW`, `SGD+M`)
   - **`TYPE_QNN` arms:**
     - `QNN-Std Split` (`LAYER_STANDARD` + `ACT_SPLIT`, `ADAMW` & `SGD+M`)
     - `QNN-Std Polar` (`LAYER_STANDARD` + `ACT_POLAR_TANH`, `ADAMW` & `SGD+M`)
     - `QNN-SO3-Equiv Polar` (`LAYER_SO3_EQUIVARIANT` + `ACT_POLAR_TANH`, `ADAMW` — expected negative control on non-SO(3) financial series)
     - `QNN-Token-Attn` (`tokenCount = L`, `attentionBlocks = 1`, `ADAMW` — on 5m tasks where CPU token path is practical)
     - `QNN-LowRank` (`lowRank = 4` / `8` compression arm on wide hidden layers)
3. **CUDA path rules (`cuda/gpu_qnn.cu`):**
   - Dense `LAYER_STANDARD` and `LAYER_SO3_EQUIVARIANT` QNNs with `GMath::TANH` hidden activations (`ACT_SPLIT` / `ACT_POLAR_TANH`) use `device = DEVICE_CUDA` (`Arm::withCuda()`) on the local RTX 4080 SUPER (16 GiB) with `batch in {64, 256, 1024}`.
   - Token/attention and low-rank arms run on the CPU path (as `gpu_qnn.cu` intentionally rejects non-dense modes).
   - Timing runs (`fin_btc_scale`) execute with `--jobs 1` so GPU/CPU timings are uncontended, separating first-run CUDA init from steady-state epochs (matching `scripts/benchqnneval/README.md`).
4. **Seeds & statistical testing:**
   - Pilot (Phase 2): 2 folds × 3 seeds on `val`.
   - Final (Phase 3): 5 folds × 5 seeds (`25` runs/arm) on locked `test`, reporting mean ± 95% Student-$t$ CI and paired Diebold–Mariano / block-bootstrap $p$-values against param-matched `DFF (ADAMW)` and Ridge/HAR-RV.
   - Return tasks (F5) report zero-cost and transaction-cost-adjusted (5 bps / 10 bps round-trip) Sharpe alongside Pearson/Spearman IC, never raw-price $R^2$.

## Phased Execution Roadmap

### Phase 0 — Engine Parity & Harness Plumbing
1. Implement `OptimizerConfig::ADAMW` in `TYPE_DFF` (`network.h`, `network.cpp`, `sgd_dff.cpp`) + add `Arm::withAdamW()` in `scripts/benchqnneval/eval_model.h`.
2. Add `TYPE_DFF` `ADAMW` unit tests and verify `cmake --build build`, `cmake --build unit-tests/build`, and `bash unit-tests/test.sh qnn` + `bash unit-tests/test.sh nn` pass.
3. Verify existing `qnn-eval-expansion` oracle / doc checks (`bash unit-tests/test.sh docs-qnneval` and `docs-tier2`) remain untouched and green.

### Phase 1 — Financial Dataset Prep & Integrity Gate
1. Write `scripts/benchqnneval/prep_financial.py` reading directly from `database/{Crypto-BTCUSD,SPY,TSLA,VXX,XOM}` into `artifacts/qnn-datasets/financial/`.
2. Run the integrity audit & save reference Persistence / Ridge / HAR-RV scores into `artifacts/qnn-datasets/financial/manifest.json`.
3. Add `scripts/benchqnneval/fin_binary.h` + `scripts/benchqnneval/tasks_financial.cpp` and wire `register_financial_tasks` into `eval_tasks.h` / `CMakeLists.txt` / `benchqnneval.sh` (`--tasks financial`).

### Phase 2 — Pilot Calibration & Throughput Profiling
1. Run `fin_spy_vol`, `fin_spy_ohlc4`, and `fin_xasset4_ret` on folds `0..1` (`val` split, 3 seeds) to calibrate `lr`, `wd2`, `batch`, epoch budget, and widths (`8, 16, 32, 64` quats).
2. Run `fin_btc_scale` (`--jobs 1`) to measure CPU vs. CUDA QNN vs. DFF throughput and verify full 880k-bar 1m runs finish comfortably within budget.
3. Lock the hyperparameter table before touching any `test` split.

### Phase 3 — Full Walk-Forward Evaluation (5 Folds × 5 Seeds)
1. Run locked `F1..F6` across all 5 walk-forward folds × 5 seeds (`--tasks financial`).
2. Run channel-permutation ablations on `F1`, `F3`, `F5`.
3. Run `fin_btc_scale` at `N = 10k, 50k, 200k, 800k` bars (`--jobs 1`).
4. Generate statistical significance comparisons (paired bootstrap / Diebold–Mariano) and accuracy-vs-compute Pareto rankings.

### Phase 4 — Documentation & Regression Snapshot
1. Extend `scripts/benchqnneval/render_tables.py` (or add `render_financial_tables.py`) to render `docs/qnn-financial-benchmarks.md` from a checked JSON snapshot (`unit-tests/data/qnn_financial_benchmark.json`).
2. Add a concise summary section in `docs/qnn-vs-dff.md` pointing to `docs/qnn-financial-benchmarks.md`, reporting wins, ties, and losses neutrally.
3. Add a doc-consistency check and run full verification before any merge/install request.

## Acceptance Gates

1. `TYPE_DFF` `ADAMW` passes unit tests (finite-difference/step equivalence, decoupled `wd2`, determinism, zero NaN/Inf) and breaks zero existing `nn` / `qnn` / `save-load` tests.
2. `prep_financial.py` passes all data-hygiene checks (zero NaN/Inf, zero OHLC ordering violations, zero timestamp overlap, purge gap `>= h`, session-boundary isolation).
3. All `TYPE_QNN` vs. `TYPE_DFF` headline comparisons include **optimizer-matched (`ADAMW` vs. `ADAMW` and `SGD+M` vs. `SGD+M`)**, **parameter-matched**, **width-matched**, and **statistical (Ridge / HAR-RV / Persistence)** baselines.
4. Channel-permutation ablation is recorded so any quaternion-specific claim is falsifiable.
5. Every published table in `docs/qnn-financial-benchmarks.md` is rendered directly from the checked JSON snapshot and passes automated doc verification.

## Authorization Boundaries

- All work stays on local branch `qnn-financial-eval`; no `git push`, no merge into `pants`, and no `make install` / `glades-trainer` rebuild until explicitly requested.
- Never commit raw or prepared files from `database/` or `artifacts/qnn-datasets/`.
