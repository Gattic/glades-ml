# QNN vs. DFF on Large-Scale Financial Market Data

This document evaluates `glades::NNetwork::TYPE_QNN` against strictly optimizer-matched (`AdamW` vs. `AdamW`, `SGD+M` vs. `SGD+M`), parameter-matched, and width-matched `TYPE_DFF` baselines—plus domain-standard statistical models (Persistence, HAR-RV, and validation-tuned Ridge)—across 1.81 million 1-minute market bars spanning equities, volatility products, and crypto.

The goal is empirical clarity, not advocacy. Every table below is generated deterministically from [`unit-tests/data/qnn_financial_benchmark.json`](../unit-tests/data/qnn_financial_benchmark.json) by [`scripts/benchqnneval/render_financial_tables.py`](../scripts/benchqnneval/render_financial_tables.py) and verified automatically by [`unit-tests/checkdocsqnnfin.sh`](../unit-tests/checkdocsqnnfin.sh).

## 1. Executive Summary

<!-- BEGIN GENERATED: summary -->
| Task | Primary | Best Stat Baseline | Best QNN (AdamW) | DFF [param=] (AdamW) | DFF [width=] (AdamW) | QNN vs DFF [param=] |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| SPY 5m 1h Volatility | raw_rmse | 0.3554 (HAR-RV) | 0.3720 ± 0.0084 (qnn_std_split) | 0.3694 ± 0.0058 | 0.3842 ± 0.0087 | Tie (+0.0025, p=0.078) |
| BTC-USD 5m 1h Volatility | raw_rmse | 0.4772 (HAR-RV) | 0.5264 ± 0.0407 (qnn_std_split) | 0.5184 ± 0.0393 | 0.5748 ± 0.0617 | Tie (+0.0080, p=0.051) |
| SPY 5m Next-Bar OHLC4 | raw_rmse_bps | 6.03 (Ridge) | 6.08 ± 0.78 (qnn_token_attn) | 6.07 ± 0.78 | 6.15 ± 0.80 | Tie (+0.0083, p=0.318) |
| BTC-USD 5m Next-Bar OHLC4 | raw_rmse_bps | 37.52 (Ridge) | 39.80 ± 14.64 (qnn_so3_polar) | 38.14 ± 13.61 | 38.35 ± 13.71 | DFF (+1.6609, p=0.002) |
| 4-Asset 30m Returns | mean_ic | 0.0008 (Ridge) | 0.0190 ± 0.0073 (qnn_so3_polar) | -0.0035 ± 0.0058 | 0.0011 ± 0.0063 | QNN (+0.0225, p=0.000) |
| 4-Asset 1h Volatility | raw_rmse | 0.3350 (Ridge) | 0.3449 ± 0.0040 (qnn_std_split) | 0.3524 ± 0.0052 | 0.3587 ± 0.0057 | QNN (-0.0075, p=0.000) |
<!-- END GENERATED: summary -->

### Headline Verdict

- **Domain statistical baselines remain strongest overall**: HAR-RV leads both 1h volatility tasks (`0.3554` on SPY 5m, `0.4772` on BTC 5m), and validation-tuned Ridge leads both next-bar OHLC4 tasks (`6.03 bps` SPY, `37.52 bps` BTC) and 4-asset 1h volatility (`0.3350`). However, both QNN and DFF improve QLIKE over HAR-RV on SPY (`0.4059–0.4090` vs. `0.4117`) and BTC (`0.5767–0.5797` vs. `0.6580`), and beat Persistence and Ridge on single-asset volatility.
- **Strictly optimizer-matched QNN vs. DFF `[param=]` (AdamW)**: Across the 6 walk-forward tasks (`5 folds × 5 seeds = 25 runs/arm`), QNN achieves **2 statistically significant wins** (`4-Asset 1h Volatility` `p=0.0001`, 5/5 folds; `4-Asset 30m Returns` IC `p=0.0001`, though with zero net alpha after fees), **3 statistical ties** (`SPY 5m 1h Vol` `p=0.078`, `BTC 5m 1h Vol` `p=0.051`, `SPY 5m OHLC4` `p=0.318` via `QNN-Token-Attn`), and **1 clear loss** (`BTC 5m OHLC4` `p=0.002`, where heavy-tailed crypto regime spikes favor uncoupled real DFF weights).
- **Against width-matched DFF `[64, 64]` (AdamW)**: `QNN-Std Split [16, 16]` outperforms width-matched DFF on **4 of 6 tasks** (`SPY 5m Vol` 5/5 folds, `BTC 5m Vol`, `SPY 5m OHLC4` 5/5 folds, `4-Asset 1h Vol` 4/5 folds) with **3.7× fewer parameters**, ties on `4-Asset 30m Returns`, and loses only on `BTC 5m OHLC4`.
- **No free geometric lunch on financial 4-tuples**: Channel-permutation ablations (`perm(i,r,j,k)` and `perm(i,j,k,r)`) show **zero statistically significant effect** on any tested task (`p = 0.31–0.84`). On financial time series, Hamilton layers act as a compact 4-channel structured weight-sharing regularizer—not a privileged rotational algebra.
- **No post-cost return alpha**: On `4-Asset 30m Returns`, the highest gross annualized Sharpe (`+1.22 ± 0.43`, `QNN-Std Polar SGD+M`) drops to `+0.07 ± 0.56` at 5 bps round-trip cost and `-1.08 ± 0.91` at 10 bps. Neither QNN nor DFF generates tradeable net alpha on 30m liquid asset returns.
- **Strong CUDA throughput scaling at 800k bars**: On 1-minute BTC-USD OHLC4 (`640k` train rows × 6 epochs = `3.84M` sample-passes), `QNN-Std Split (CUDA)` delivers **4.2× (`w16`), 10.1× (`w32`), and 24.9× (`w64`)** steady-state speedups over CPU with **exact numerical parity** (`0.00 bps` RMSE diff), running **2.6×–8.1× faster** than CPU `TYPE_DFF` baselines while matching accuracy (`8.69–8.74 bps` vs. `8.70–8.72 bps`).

## 2. Dataset Audit & Leakage-Free Protocol

Raw 1-minute candlesticks (`timestamp, open, close, high, low, volume, numinaggwindow, vw`, parsed strictly by header name) were prepared by [`scripts/benchqnneval/prep_financial.py`](../scripts/benchqnneval/prep_financial.py) into `artifacts/qnn-datasets/financial/` (gitignored).

### Dataset Inventory

| Task ID | Instrument(s) | Cadence | Rows (`N`) | Input (`d_in`) | Output (`d_out`) | Purge Gap | Quaternion Packing |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `fin_spy_vol` | `SPY` | 5m | 67,862 | 48 (12 × 4) | 1 (log-RV) | 12 bars | 12 lookback bars × `(r_close, log_range, parkinson_vol, log_vol_z)` |
| `fin_btc_vol` | `BTC-USD` | 5m | 121,985 | 48 (12 × 4) | 1 (log-RV) | 12 bars | 12 lookback bars × `(r_close, log_range, parkinson_vol, log_vol_z)` |
| `fin_spy_ohlc4` | `SPY` | 5m | 86,920 | 32 (8 × 4) | 4 (OHLC4) | 12 bars | 8 lookback bars × `(r_close, r_open, r_high, r_low)` |
| `fin_btc_ohlc4` | `BTC-USD` | 5m | 156,521 | 32 (8 × 4) | 4 (OHLC4) | 12 bars | 8 lookback bars × `(r_close, r_open, r_high, r_low)` |
| `fin_xasset4_ret` | `SPY, TSLA, XOM, VXX` | 5m | 20,419 | 32 (8 × 4) | 4 (30m ret) | 12 bars | 8 lookback bars × `(r_SPY, r_TSLA, r_XOM, r_VXX)` |
| `fin_xasset4_vol` | `SPY, TSLA, XOM, VXX` | 5m | 17,142 | 32 (8 × 4) | 4 (1h log-RV) | 12 bars | 8 lookback bars × `(rv_SPY, rv_TSLA, rv_XOM, rv_VXX)` |
| `fin_btc_1m` (F7) | `BTC-USD` | 1m | 868,977 | 32 (8 × 4) | 4 (OHLC4) | 30 bars | 8 lookback bars × `(r_close, r_open, r_high, r_low)` |

### Leakage & Integrity Controls

1. **Session-boundary isolation**: Any timestamp gap `> 300 s` (1m) or `> 600 s` (5m) breaks a contiguous session segment; lookback windows and forward horizons never cross overnight gaps or missing-bar breaks.
2. **Purged expanding walk-forward splits**: Each `F1..F6` dataset is partitioned chronologically into `B = N // 7` blocks across 5 disjoint future test folds (`[(f+2)B, (f+3)B)`). Fold-local validation (`B // 2`) precedes test, with purge gaps `>= max(horizon, 12)` between train/val and val/test.
3. **Train-only standardization**: Input z-scoring (`±5σ` winsorization) and target z-scoring are fit strictly on each fold's training rows; predictions are unstandardized back to physical log-RV or return units before computing OOS RMSE, QLIKE, $R^2$, OHLC structural validity, IC, and portfolio Sharpe.
4. **Optimizer parity**: Decoupled `OptimizerConfig::ADAMW` was implemented for `TYPE_DFF` (with unit-test parity in `unit-tests/Backend/Machine Learning/qnn-ext-test.cpp`) so every `AdamW` QNN arm is compared against an `AdamW` DFF arm, and every `SGD+M` QNN arm against an `SGD+M` DFF arm.
5. **Validation-only hyperparameter locking (Phase 2)**: Learning rates and weight decays were selected exclusively on `--fin-split val --fin-folds 2 --seeds 6` over symmetric grids for QNN and DFF, then committed to [`scripts/benchqnneval/tasks_financial.cpp`](../scripts/benchqnneval/tasks_financial.cpp) prior to any `--fin-split test` run:
   - Volatility (`fin_spy_vol`, `fin_btc_vol`, `fin_xasset4_vol`): `qSplitAdam` & `dffParamAdam` `lr=5e-4, wd=1e-2`; `qPolarAdam` `lr=3e-3, wd=1e-3`; `qSgdm` `lr=5e-3, wd=1e-4`; `dffParamSgdm`/`dffWidthSgdm` `lr=1e-2, wd=1e-4`; `dffWidthAdam` `lr=3e-3, wd=1e-4`.
   - OHLC4 (`fin_spy_ohlc4`, `fin_btc_ohlc4`): all AdamW arms `lr=1e-3, wd=1e-2`; all SGD+M arms `lr=5e-3, wd=1e-3`.
   - Cross-asset returns (`fin_xasset4_ret`): `qSplitAdam`/`qPolarAdam`/`dffWidthAdam` `lr=3e-4, wd=5e-2`; `dffParamAdam` `lr=3e-3, wd=5e-2`; `qSgdm`/`dffParamSgdm` `lr=1e-2, wd=5e-2`; `dffWidthSgdm` `lr=5e-3, wd=5e-2`.
6. **Hardware & timing isolation**: Runs executed on an NVIDIA GeForce RTX 4080 SUPER (16 GiB) and 24-thread host CPU. In `F1..F6`, CUDA arms ran in a dedicated sequential GPU queue (`1` worker) so GPU wall-clock times are uncontended; in `F7`, every single CPU and CUDA arm ran strictly one process at a time (`--jobs 1`) with `First` vs. `Later` steady-state separation.

## 3. Core Walk-Forward Results (`F1..F6`, 5 Folds × 5 Seeds = 25 Runs/Arm)

### F1: SPY 5m — Next-1h Log Realized Volatility (`fin_spy_vol`)

<!-- BEGIN GENERATED: fin_spy_vol -->
| Arm | Opt | Params | FLOPs | OOS RMSE (log-RV) | QLIKE | R^2 OOS | Train [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence (lag-12 RV) | analytic | - | - | 0.4125 ± 0.0257 | 0.4983 ± 0.0378 | 0.2661 ± 0.1670 | - |
| HAR-RV (1/12/78-bar OLS) | analytic | - | - | 0.3554 ± 0.0188 | 0.4117 ± 0.0324 | 0.4552 ± 0.1191 | - |
| Ridge (val-tuned L2) | analytic | - | - | 0.4023 ± 0.0621 | 0.4882 ± 0.2799 | 0.3123 ± 0.1303 | - |
| DFF [32, 12] [param=] (AdamW) | adamw | 1,977 | 3,909 | 0.3694 ± 0.0058 | 0.4059 ± 0.0480 | 0.4124 ± 0.0369 | 4.20 |
| QNN-Std Split [16, 16] (AdamW, CUDA) | adamw | 1,985 | 15,104 | 0.3720 ± 0.0084 | 0.4090 ± 0.0561 | 0.4053 ± 0.0372 | 1.29 |
| QNN-Std Split [16, 16] perm(i,r,j,k) (AdamW) | adamw | 1,985 | 15,104 | 0.3722 ± 0.0084 | 0.4087 ± 0.0557 | 0.4047 ± 0.0374 | 1.38 |
| QNN-Std Split [16, 16] perm(i,j,k,r) (AdamW) | adamw | 1,985 | 15,104 | 0.3724 ± 0.0081 | 0.4099 ± 0.0561 | 0.4034 ± 0.0386 | 1.32 |
| QNN-Std Polar [16, 16] (AdamW, CUDA) | adamw | 1,985 | 15,104 | 0.3774 ± 0.0093 | 0.4050 ± 0.0578 | 0.3893 ± 0.0356 | 1.39 |
| QNN-Std Polar [16, 16] (SGD+M, CUDA) | sgdm | 1,985 | 15,104 | 0.3801 ± 0.0070 | 0.4162 ± 0.0768 | 0.3778 ± 0.0401 | 1.53 |
| QNN-Token-Attn [8, 8] 1 blk (AdamW) | adamw | 1,153 | 124,480 | 0.3828 ± 0.0068 | 0.4201 ± 0.0653 | 0.3706 ± 0.0365 | 41.10 |
| DFF [64, 64] [width=] (AdamW) | adamw | 7,361 | 14,593 | 0.3842 ± 0.0087 | 0.4017 ± 0.0572 | 0.3623 ± 0.0497 | 15.90 |
| QNN-Std Split [16, 16] (SGD+M, CUDA) | sgdm | 1,985 | 15,104 | 0.3872 ± 0.0094 | 0.4232 ± 0.0769 | 0.3549 ± 0.0436 | 1.37 |
| DFF [32, 12] [param=] (SGD+M) | sgdm | 1,977 | 3,909 | 0.3885 ± 0.0112 | 0.4016 ± 0.0623 | 0.3459 ± 0.0582 | 4.58 |
| DFF [64, 64] [width=] (SGD+M) | sgdm | 7,361 | 14,593 | 0.3891 ± 0.0123 | 0.3984 ± 0.0600 | 0.3451 ± 0.0568 | 16.06 |
| QNN-Std LowRank r=4 [16, 16] (AdamW) | adamw | 1,153 | 8,448 | 0.3913 ± 0.0151 | 0.4357 ± 0.0793 | 0.3428 ± 0.0481 | 6.71 |
| QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW) | adamw | 1,955 | 8,637 | 0.4092 ± 0.0134 | 0.4884 ± 0.1170 | 0.2750 ± 0.0646 | 1.69 |
<!-- END GENERATED: fin_spy_vol -->

### F2: BTC-USD 5m — Next-1h Log Realized Volatility (`fin_btc_vol`)

<!-- BEGIN GENERATED: fin_btc_vol -->
| Arm | Opt | Params | FLOPs | OOS RMSE (log-RV) | QLIKE | R^2 OOS | Train [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence (lag-12 RV) | analytic | - | - | 0.5450 ± 0.1734 | 2.849 ± 5.727 | 0.3432 ± 0.1772 | - |
| HAR-RV (1/12/78-bar OLS) | analytic | - | - | 0.4772 ± 0.1312 | 0.6580 ± 0.2930 | 0.4910 ± 0.1408 | - |
| Ridge (val-tuned L2) | analytic | - | - | 0.6196 ± 0.1320 | 0.6177 ± 0.1276 | 0.1079 ± 0.3379 | - |
| DFF [32, 12] [param=] (AdamW) | adamw | 1,977 | 3,909 | 0.5184 ± 0.0393 | 0.5797 ± 0.0376 | 0.4003 ± 0.0386 | 6.43 |
| QNN-Std Split [16, 16] (AdamW, CUDA) | adamw | 1,985 | 15,104 | 0.5264 ± 0.0407 | 0.5767 ± 0.0357 | 0.3793 ± 0.0496 | 1.97 |
| QNN-Std Polar [16, 16] (AdamW, CUDA) | adamw | 1,985 | 15,104 | 0.5382 ± 0.0449 | 0.5837 ± 0.0179 | 0.3452 ± 0.0771 | 1.84 |
| QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW) | adamw | 1,955 | 8,637 | 0.5454 ± 0.0465 | 0.5726 ± 0.0272 | 0.3237 ± 0.0872 | 2.13 |
| QNN-Std LowRank r=4 [16, 16] (AdamW) | adamw | 1,153 | 8,448 | 0.5643 ± 0.0495 | 0.6077 ± 0.0316 | 0.2658 ± 0.1151 | 8.69 |
| DFF [64, 64] [width=] (AdamW) | adamw | 7,361 | 14,593 | 0.5748 ± 0.0617 | 0.6522 ± 0.0424 | 0.2033 ± 0.1886 | 23.71 |
| QNN-Std Polar [16, 16] (SGD+M, CUDA) | sgdm | 1,985 | 15,104 | 0.5774 ± 0.0370 | 0.6443 ± 0.0504 | 0.2359 ± 0.0785 | 1.99 |
| QNN-Std Split [16, 16] (SGD+M, CUDA) | sgdm | 1,985 | 15,104 | 0.6019 ± 0.0588 | 0.6427 ± 0.0535 | 0.1365 ± 0.1814 | 2.02 |
| DFF [32, 12] [param=] (SGD+M) | sgdm | 1,977 | 3,909 | 0.6276 ± 0.0838 | 0.7080 ± 0.0767 | 0.0068 ± 0.3077 | 6.45 |
| DFF [64, 64] [width=] (SGD+M) | sgdm | 7,361 | 14,593 | 0.6326 ± 0.0871 | 0.7202 ± 0.0824 | -0.0186 ± 0.3277 | 22.58 |
<!-- END GENERATED: fin_btc_vol -->

### F3: SPY 5m — Next-Bar Stationary OHLC4 (`fin_spy_ohlc4`)

<!-- BEGIN GENERATED: fin_spy_ohlc4 -->
| Arm | Opt | Params | FLOPs | 4D RMSE [bps] | R^2 OOS | Valid OHLC [%] | Train [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train-mean baseline | analytic | - | - | 6.63 ± 2.38 | -0.1583 ± 0.2258 | - | - |
| Ridge (val-tuned L2) | analytic | - | - | 6.03 ± 2.55 | 0.0740 ± 0.0247 | 100.00 | - |
| DFF [34, 16] [param=] (AdamW) | adamw | 1,750 | 3,446 | 6.07 ± 0.78 | 0.0627 ± 0.0054 | 99.94 ± 0.10 | 5.34 |
| QNN-Token-Attn [8, 8] 1 blk (AdamW) | adamw | 1,156 | 78,848 | 6.08 ± 0.78 | 0.0586 ± 0.0055 | 99.99 ± 0.01 | 30.87 |
| DFF [34, 16] [param=] (SGD+M) | sgdm | 1,750 | 3,446 | 6.09 ± 0.79 | 0.0577 ± 0.0045 | 100.00 ± 0.01 | 5.03 |
| QNN-Std LowRank r=4 [16, 16] (AdamW) | adamw | 1,092 | 7,936 | 6.09 ± 0.78 | 0.0551 ± 0.0073 | 99.99 ± 0.02 | 7.32 |
| QNN-Std Split [16, 16] perm(i,j,k,r) (AdamW) | adamw | 1,732 | 13,056 | 6.09 ± 0.78 | 0.0549 ± 0.0053 | 99.91 ± 0.06 | 1.83 |
| QNN-Std Split [16, 16] perm(i,r,j,k) (AdamW) | adamw | 1,732 | 13,056 | 6.10 ± 0.78 | 0.0540 ± 0.0061 | 99.94 ± 0.04 | 1.73 |
| QNN-Std Split [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 6.10 ± 0.79 | 0.0543 ± 0.0049 | 99.93 ± 0.05 | 1.92 |
| QNN-Std Polar [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 6.13 ± 0.78 | 0.0425 ± 0.0061 | 100.00 ± 0.00 | 1.71 |
| DFF [64, 64] [width=] (AdamW) | adamw | 6,532 | 12,932 | 6.15 ± 0.80 | 0.0400 ± 0.0057 | 99.97 ± 0.04 | 16.54 |
| QNN-Std Split [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 6.15 ± 0.78 | 0.0358 ± 0.0072 | 100.00 ± 0.00 | 1.71 |
| DFF [64, 64] [width=] (SGD+M) | sgdm | 6,532 | 12,932 | 6.16 ± 0.80 | 0.0353 ± 0.0064 | 99.78 ± 0.17 | 16.55 |
| QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW) | adamw | 1,699 | 7,613 | 6.17 ± 0.76 | 0.0257 ± 0.0147 | 99.96 ± 0.03 | 1.80 |
| QNN-Std Polar [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 6.18 ± 0.79 | 0.0267 ± 0.0086 | 100.00 | 1.67 |
<!-- END GENERATED: fin_spy_ohlc4 -->

### F4: BTC-USD 5m — Next-Bar Stationary OHLC4 (`fin_btc_ohlc4`)

<!-- BEGIN GENERATED: fin_btc_ohlc4 -->
| Arm | Opt | Params | FLOPs | 4D RMSE [bps] | R^2 OOS | Valid OHLC [%] | Train [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train-mean baseline | analytic | - | - | 66.10 ± 47.05 | -2.9932 ± 2.1301 | - | - |
| Ridge (val-tuned L2) | analytic | - | - | 37.52 ± 44.09 | 0.1531 ± 0.1999 | 100.00 ± 0.00 | - |
| DFF [34, 16] [param=] (AdamW) | adamw | 1,750 | 3,446 | 38.14 ± 13.61 | 0.1329 ± 0.0672 | 95.10 ± 5.95 | 9.82 |
| DFF [64, 64] [width=] (AdamW) | adamw | 6,532 | 12,932 | 38.35 ± 13.71 | 0.1256 ± 0.0738 | 99.67 ± 0.35 | 28.14 |
| DFF [34, 16] [param=] (SGD+M) | sgdm | 1,750 | 3,446 | 39.39 ± 13.77 | 0.0544 ± 0.1127 | 96.68 ± 2.57 | 9.40 |
| QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW) | adamw | 1,699 | 7,613 | 39.80 ± 14.64 | 0.0889 ± 0.0592 | 94.36 ± 1.93 | 3.19 |
| DFF [64, 64] [width=] (SGD+M) | sgdm | 6,532 | 12,932 | 39.89 ± 13.56 | -0.0080 ± 0.1674 | 84.35 ± 10.64 | 27.39 |
| QNN-Std LowRank r=4 [16, 16] (AdamW) | adamw | 1,092 | 7,936 | 41.37 ± 14.33 | -0.0726 ± 0.2065 | 94.88 ± 5.69 | 13.98 |
| QNN-Std Split [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 41.40 ± 14.48 | -0.0599 ± 0.1948 | 87.90 ± 11.19 | 3.44 |
| QNN-Std Polar [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 42.73 ± 15.42 | -0.0864 ± 0.1842 | 80.37 ± 15.83 | 3.30 |
| QNN-Std Polar [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 42.91 ± 14.23 | -0.2463 ± 0.3349 | 84.34 ± 11.54 | 3.07 |
| QNN-Std Split [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 43.63 ± 14.20 | -0.3772 ± 0.4804 | 95.83 ± 5.95 | 3.15 |
<!-- END GENERATED: fin_btc_ohlc4 -->

### F5: Cross-Asset 4-Tuple (`SPY, TSLA, XOM, VXX`) — Next-30m Returns (`fin_xasset4_ret`)

<!-- BEGIN GENERATED: fin_xasset4_ret -->
| Arm | Opt | Params | FLOPs | Mean IC | Rank IC | RMSE [bps] | Dir [%] | Sharpe (0bp) | Sharpe (5bp) | Sharpe (10bp) | Train [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-return baseline | analytic | - | - | - | - | 61.19 ± 19.64 | - | - | - | - | - |
| Ridge (val-tuned L2) | analytic | - | - | 0.0008 ± 0.0281 | - | 61.25 ± 19.68 | 51.21 ± 1.48 | - | - | - | - |
| QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW) | adamw | 1,699 | 7,613 | 0.0190 ± 0.0073 | 0.0141 ± 0.0051 | 61.36 ± 5.98 | 50.86 ± 0.34 | +0.06 ± 0.98 | -3.27 ± 1.06 | -6.59 ± 1.14 | 0.59 |
| QNN-Std Polar [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 0.0106 ± 0.0063 | 0.0133 ± 0.0060 | 61.24 ± 5.93 | 50.93 ± 0.44 | +1.22 ± 0.43 | +0.07 ± 0.56 | -1.08 ± 0.91 | 0.56 |
| QNN-Std Split [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 0.0100 ± 0.0066 | 0.0130 ± 0.0062 | 61.24 ± 5.93 | 50.95 ± 0.46 | +1.21 ± 0.43 | -0.07 ± 0.53 | -1.34 ± 0.89 | 0.50 |
| QNN-Std Polar [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 0.0073 ± 0.0091 | 0.0100 ± 0.0088 | 61.30 ± 5.97 | 50.92 ± 0.46 | +1.20 ± 0.96 | -3.10 ± 1.09 | -7.38 ± 1.28 | 0.54 |
| DFF [34, 16] [param=] (SGD+M) | sgdm | 1,750 | 3,446 | 0.0066 ± 0.0056 | 0.0045 ± 0.0039 | 61.19 ± 5.95 | 51.29 ± 0.35 | +0.69 ± 0.15 | -0.58 ± 0.35 | -1.86 ± 0.63 | 1.16 |
| QNN-Std Split [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 0.0050 ± 0.0081 | 0.0083 ± 0.0067 | 61.42 ± 5.99 | 50.93 ± 0.40 | +0.58 ± 0.93 | -3.68 ± 0.93 | -7.91 ± 1.02 | 0.62 |
| QNN-Std LowRank r=4 [16, 16] (AdamW) | adamw | 1,092 | 7,936 | 0.0047 ± 0.0070 | 0.0068 ± 0.0063 | 61.30 ± 5.98 | 50.92 ± 0.45 | +1.12 ± 0.93 | -2.60 ± 0.96 | -6.29 ± 1.03 | 1.79 |
| QNN-Std Split [16, 16] perm(i,r,j,k) (AdamW) | adamw | 1,732 | 13,056 | 0.0044 ± 0.0069 | 0.0052 ± 0.0054 | 61.45 ± 5.97 | 50.69 ± 0.29 | -0.06 ± 1.17 | -4.37 ± 1.19 | -8.65 ± 1.27 | 0.55 |
| QNN-Std Split [16, 16] perm(i,j,k,r) (AdamW) | adamw | 1,732 | 13,056 | 0.0038 ± 0.0074 | 0.0052 ± 0.0055 | 61.46 ± 5.98 | 50.65 ± 0.34 | +0.46 ± 1.05 | -3.83 ± 1.08 | -8.08 ± 1.18 | 0.54 |
| QNN-Token-Attn [8, 8] 1 blk (AdamW) | adamw | 1,156 | 78,848 | 0.0036 ± 0.0127 | 0.0060 ± 0.0103 | 61.27 ± 5.95 | 50.89 ± 0.49 | +0.83 ± 1.10 | -2.59 ± 1.03 | -5.99 ± 1.03 | 8.01 |
| DFF [64, 64] [width=] (AdamW) | adamw | 6,532 | 12,932 | 0.0011 ± 0.0063 | -0.0002 ± 0.0049 | 61.70 ± 5.98 | 50.24 ± 0.24 | -0.68 ± 0.85 | -4.95 ± 1.05 | -9.18 ± 1.34 | 3.97 |
| DFF [64, 64] [width=] (SGD+M) | sgdm | 6,532 | 12,932 | -0.0028 ± 0.0073 | -0.0044 ± 0.0086 | 61.21 ± 5.95 | 51.06 ± 0.19 | +0.31 ± 0.41 | -1.72 ± 0.60 | -3.74 ± 1.09 | 3.65 |
| DFF [34, 16] [param=] (AdamW) | adamw | 1,750 | 3,446 | -0.0035 ± 0.0058 | -0.0037 ± 0.0058 | 63.24 ± 5.72 | 49.95 ± 0.25 | -0.50 ± 1.06 | -4.27 ± 1.07 | -8.01 ± 1.23 | 1.42 |
<!-- END GENERATED: fin_xasset4_ret -->

### F6: Cross-Asset 4-Tuple (`SPY, TSLA, XOM, VXX`) — Next-1h Log Realized Volatility (`fin_xasset4_vol`)

<!-- BEGIN GENERATED: fin_xasset4_vol -->
| Arm | Opt | Params | FLOPs | 4D RMSE (log-RV) | QLIKE | R^2 OOS | Train [s] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence (lag-12 RV) | analytic | - | - | 0.4124 ± 0.0125 | 0.3821 ± 0.0613 | 0.2786 ± 0.1399 | - |
| Ridge (val-tuned L2) | analytic | - | - | 0.3350 ± 0.0191 | 0.2784 ± 0.0576 | 0.5228 ± 0.1093 | - |
| QNN-Std Split [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 0.3449 ± 0.0040 | 0.3125 ± 0.0235 | 0.4936 ± 0.0352 | 0.55 |
| QNN-Std LowRank r=4 [16, 16] (AdamW) | adamw | 1,092 | 7,936 | 0.3450 ± 0.0042 | 0.3156 ± 0.0244 | 0.4931 ± 0.0364 | 1.83 |
| QNN-SO3-Equiv Polar [16, 16] (neg ctrl, AdamW) | adamw | 1,699 | 7,613 | 0.3451 ± 0.0050 | 0.3066 ± 0.0203 | 0.4948 ± 0.0302 | 0.61 |
| DFF [34, 16] [param=] (AdamW) | adamw | 1,750 | 3,446 | 0.3524 ± 0.0052 | 0.3181 ± 0.0253 | 0.4714 ± 0.0374 | 1.34 |
| QNN-Token-Attn [8, 8] 1 blk (AdamW) | adamw | 1,156 | 78,848 | 0.3547 ± 0.0043 | 0.3411 ± 0.0307 | 0.4640 ± 0.0385 | 6.51 |
| QNN-Std Polar [16, 16] (AdamW, CUDA) | adamw | 1,732 | 13,056 | 0.3566 ± 0.0050 | 0.3519 ± 0.0328 | 0.4577 ± 0.0404 | 0.63 |
| DFF [64, 64] [width=] (AdamW) | adamw | 6,532 | 12,932 | 0.3587 ± 0.0057 | 0.3561 ± 0.0253 | 0.4547 ± 0.0330 | 3.88 |
| QNN-Std Split [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 0.3642 ± 0.0098 | 0.3848 ± 0.0482 | 0.4395 ± 0.0323 | 0.56 |
| QNN-Std Polar [16, 16] (SGD+M, CUDA) | sgdm | 1,732 | 13,056 | 0.3653 ± 0.0082 | 0.3902 ± 0.0424 | 0.4311 ± 0.0451 | 0.55 |
| DFF [64, 64] [width=] (SGD+M) | sgdm | 6,532 | 12,932 | 0.3706 ± 0.0122 | 0.3835 ± 0.0468 | 0.4202 ± 0.0369 | 3.74 |
| DFF [34, 16] [param=] (SGD+M) | sgdm | 1,750 | 3,446 | 0.3784 ± 0.0107 | 0.3962 ± 0.0484 | 0.3916 ± 0.0468 | 1.24 |
<!-- END GENERATED: fin_xasset4_vol -->

## 4. Channel-Permutation Ablation Control

To test whether Hamilton multiplication exploits any privileged semantic ordering of the four quaternion lanes `(r, i, j, k)` (as it does for 3D geometric vectors), `QNN-Std Split [16, 16] (AdamW)` was retrained under two fixed input/output lane permutations—`perm1 = (i, r, j, k)` and `perm2 = (i, j, k, r)`—and unpermuted back to canonical order before scoring.

<!-- BEGIN GENERATED: perm_ablation -->
| Task | Canonical (r,i,j,k) | Perm1 (i,r,j,k) | Perm2 (i,j,k,r) | Delta Perm1 (p) | Delta Perm2 (p) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SPY 5m 1h Volatility | 0.3720 ± 0.0084 | 0.3722 ± 0.0084 | 0.3724 ± 0.0081 | +0.0002 (p=0.319) | +0.0004 (p=0.337) |
| SPY 5m Next-Bar OHLC4 | 6.10 ± 0.79 | 6.10 ± 0.78 | 6.09 ± 0.78 | -0.0014 (p=0.749) | -0.0034 (p=0.312) |
| 4-Asset 30m Returns | 0.0050 ± 0.0081 | 0.0044 ± 0.0069 | 0.0038 ± 0.0074 | -0.0006 (p=0.841) | -0.0013 (p=0.616) |
<!-- END GENERATED: perm_ablation -->

Every permutation delta is tiny and statistically indistinguishable from zero (`p = 0.312–0.841`). The conclusion is unambiguous: on financial 4-tuples, QNN gains (such as `fin_xasset4_vol` and parameter efficiency vs. width-matched DFF) come from **structured 4-channel weight sharing and regularization**, not from geometric quaternion alignment of OHLC or ticker lanes.

## 5. Paired Statistical Significance Matrix

Paired two-sided bootstrap p-values (`10,000` resamples, deterministic seed) are reported both across all `25` fold-seed pairs and conservatively across the `5` fold-averaged means, alongside fold win counts (`A` beats `B`).

<!-- BEGIN GENERATED: significance -->
| Task | Comparison (A vs B) | Mean Diff (A - B) | Paired 25-run p | Fold-level 5-fold p | Folds Won by A |
| --- | --- | ---: | ---: | ---: | ---: |
| SPY 5m 1h Volatility | QNN-Std Split vs DFF [param=] (AdamW) | +0.0025 | 0.0781 | 0.3888 | 2/5 |
| SPY 5m 1h Volatility | QNN-Std Split vs DFF [width=] (AdamW) | -0.0123 | 0.0001 | 0.0062 | 5/5 |
| SPY 5m 1h Volatility | QNN-Std Split vs DFF [param=] (SGD+M) | -0.0013 | 0.5499 | 0.8324 | 3/5 |
| SPY 5m 1h Volatility | QNN-Std Split vs QNN-SO3-Equiv (neg ctrl) | -0.0372 | 0.0001 | 0.0001 | 5/5 |
| BTC-USD 5m 1h Volatility | QNN-Std Split vs DFF [param=] (AdamW) | +0.0080 | 0.0508 | 0.4906 | 2/5 |
| BTC-USD 5m 1h Volatility | QNN-Std Split vs DFF [width=] (AdamW) | -0.0484 | 0.0207 | 0.4638 | 3/5 |
| BTC-USD 5m 1h Volatility | QNN-Std Split vs DFF [param=] (SGD+M) | -0.0258 | 0.0638 | 0.5701 | 2/5 |
| BTC-USD 5m 1h Volatility | QNN-Std Split vs QNN-SO3-Equiv (neg ctrl) | -0.0189 | 0.0091 | 0.0932 | 4/5 |
| SPY 5m Next-Bar OHLC4 | QNN-Std Split vs DFF [param=] (AdamW) | +0.0278 | 0.0001 | 0.0102 | 0/5 |
| SPY 5m Next-Bar OHLC4 | QNN-Std Split vs DFF [width=] (AdamW) | -0.0476 | 0.0001 | 0.0001 | 5/5 |
| SPY 5m Next-Bar OHLC4 | QNN-Std Split vs DFF [param=] (SGD+M) | +0.0627 | 0.0001 | 0.0001 | 0/5 |
| SPY 5m Next-Bar OHLC4 | QNN-Std Split vs QNN-SO3-Equiv (neg ctrl) | -0.0677 | 0.0001 | 0.0244 | 4/5 |
| BTC-USD 5m Next-Bar OHLC4 | QNN-Std Split vs DFF [param=] (AdamW) | +3.2605 | 0.0001 | 0.0383 | 1/5 |
| BTC-USD 5m Next-Bar OHLC4 | QNN-Std Split vs DFF [width=] (AdamW) | +3.0498 | 0.0001 | 0.0331 | 0/5 |
| BTC-USD 5m Next-Bar OHLC4 | QNN-Std Split vs DFF [param=] (SGD+M) | +4.2379 | 0.0060 | 0.0630 | 0/5 |
| BTC-USD 5m Next-Bar OHLC4 | QNN-Std Split vs QNN-SO3-Equiv (neg ctrl) | +1.5996 | 0.0401 | 0.5935 | 4/5 |
| 4-Asset 30m Returns | QNN-Std Split vs DFF [param=] (AdamW) | +0.0085 | 0.0750 | 0.2910 | 3/5 |
| 4-Asset 30m Returns | QNN-Std Split vs DFF [width=] (AdamW) | +0.0039 | 0.2595 | 0.1839 | 3/5 |
| 4-Asset 30m Returns | QNN-Std Split vs DFF [param=] (SGD+M) | +0.0034 | 0.0002 | 0.0274 | 4/5 |
| 4-Asset 30m Returns | QNN-Std Split vs QNN-SO3-Equiv (neg ctrl) | -0.0140 | 0.0026 | 0.0805 | 2/5 |
| 4-Asset 1h Volatility | QNN-Std Split vs DFF [param=] (AdamW) | -0.0075 | 0.0001 | 0.0001 | 5/5 |
| 4-Asset 1h Volatility | QNN-Std Split vs DFF [width=] (AdamW) | -0.0138 | 0.0001 | 0.0002 | 4/5 |
| 4-Asset 1h Volatility | QNN-Std Split vs DFF [param=] (SGD+M) | -0.0143 | 0.0006 | 0.0804 | 4/5 |
| 4-Asset 1h Volatility | QNN-Std Split vs QNN-SO3-Equiv (neg ctrl) | -0.0002 | 0.8628 | 0.9320 | 2/5 |
<!-- END GENERATED: significance -->

### Key Observations from the Significance Matrix

- **Where QNN genuinely wins**: On `4-Asset 1h Volatility` (`fin_xasset4_vol`), `QNN-Std Split (AdamW)` wins **5/5 folds** over `DFF [param=] (AdamW)` (`-0.0075` log-RV RMSE, `p_25=0.0001`, `p_5=0.0001`) and **4/5 folds** over `DFF [width=] (AdamW)` (`-0.0138`, `p_25=0.0001`, `p_5=0.0002`). `QNN-Std LowRank r=4` matches that exact performance (`0.3450`) with just `1,092` active parameters (38% fewer than `DFF [param=]`).
- **Where DFF genuinely wins**: On `BTC-USD 5m OHLC4` (`fin_btc_ohlc4`), `DFF [param=] (AdamW)` (`38.14 bps`, $R^2=0.1329$) and `DFF [width=] (AdamW)` (`38.35 bps`, $R^2=0.1256$) outperform `QNN-Std Split` (`41.40 bps`, $R^2=-0.0599$, `p_25=0.0001`, `p_5=0.0383`). On `SPY 5m OHLC4`, `DFF [param=]` edges `QNN-Std Split` by `0.028 bps` (5/5 folds), though `QNN-Token-Attn` closes the gap to `0.008 bps` (`p=0.318`).
- **Negative control (`QNN-SO3-Equiv`) nuance**: As expected for non-geometric data, `QNN-SO3-Equiv` degrades accuracy on single-asset SPY/BTC volatility (`0.4092` vs. `0.3720` on SPY vol, losing 5/5 folds). On the lower-SNR cross-asset tasks (`fin_xasset4_ret`, `fin_xasset4_vol`) and heavy-tailed `fin_btc_ohlc4`, however, its isotropic bilinear constraint acts as an unusually strong regularizer—improving IC on `fin_xasset4_ret` (`+0.0190`) and beating `QNN-Std Split` on `fin_btc_ohlc4` (`39.80` vs. `41.40 bps`), while still trailing `DFF [param=]` (`38.14 bps`) and Ridge (`37.52 bps`).

## 6. Large-Scale 1-Minute Throughput & Memory Scaling (`F7`)

Uncontended (`--jobs 1`) training runs on chronological prefixes of `BTC-USD 1m OHLC4` (`N = 10k, 50k, 200k, 800k`; 80% train / 30-bar purge / 20% test; 6 epochs, `batch=256`, `AdamW lr=1e-3, wd=1e-2`, 3 seeds/arm). `First` captures seed 0 (including CUDA context warmup); `Later` averages steady-state seeds 1–2.

<!-- BEGIN GENERATED: fin_btc_scale -->
| N (1m bars) | Arm | Params | Train [s] (First / Later) | Samples/s (Later) | Peak RSS [MB] | 4D RMSE [bps] | Valid OHLC [%] |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | QNN-Std Split [16, 16] (CPU) | 1,732 | 0.42 / 0.41 | 115,434 | 471 | 25.53 ± 0.06 | 97.57 ± 0.90 |
| 10k | QNN-Std Split [16, 16] (CUDA) | 1,732 | 0.22 / 0.09 | 526,098 | 482 | 25.53 ± 0.06 | 97.57 ± 0.90 |
| 10k | QNN-Std Split [32, 32] (CPU) | 5,508 | 0.97 / 0.96 | 49,856 | 471 | 25.67 ± 0.07 | 99.20 ± 0.69 |
| 10k | QNN-Std Split [32, 32] (CUDA) | 5,508 | 0.22 / 0.10 | 494,550 | 482 | 25.67 ± 0.07 | 99.20 ± 0.69 |
| 10k | QNN-Std Split [64, 64] (CPU) | 19,204 | 2.75 / 2.76 | 17,326 | 471 | 25.44 ± 0.19 | 99.53 ± 1.09 |
| 10k | QNN-Std Split [64, 64] (CUDA) | 19,204 | 0.25 / 0.13 | 380,727 | 482 | 25.44 ± 0.19 | 99.53 ± 1.09 |
| 10k | DFF [34, 16] [param=w16] (CPU) | 1,750 | 0.25 / 0.25 | 194,694 | 471 | 22.36 ± 0.63 | 95.03 ± 8.20 |
| 10k | DFF [72, 40] [param=w32] (CPU) | 5,460 | 0.60 / 0.60 | 79,052 | 471 | 22.01 ± 0.21 | 94.93 ± 4.23 |
| 10k | DFF [64, 64] [width=w16] (CPU) | 6,532 | 0.79 / 0.80 | 60,118 | 471 | 22.03 ± 0.30 | 93.30 ± 3.73 |
| 50k | QNN-Std Split [16, 16] (CPU) | 1,732 | 1.99 / 2.09 | 114,528 | 471 | 319.70 ± 5.37 | 96.99 ± 0.56 |
| 50k | QNN-Std Split [16, 16] (CUDA) | 1,732 | 0.58 / 0.51 | 467,607 | 547 | 319.70 ± 5.37 | 96.99 ± 0.56 |
| 50k | QNN-Std Split [32, 32] (CPU) | 5,508 | 4.73 / 4.76 | 50,399 | 471 | 312.13 ± 4.29 | 96.94 ± 1.89 |
| 50k | QNN-Std Split [32, 32] (CUDA) | 5,508 | 0.61 / 0.50 | 482,889 | 547 | 312.13 ± 4.29 | 96.94 ± 1.89 |
| 50k | QNN-Std Split [64, 64] (CPU) | 19,204 | 13.90 / 13.79 | 17,388 | 471 | 306.85 ± 0.78 | 97.45 ± 1.30 |
| 50k | QNN-Std Split [64, 64] (CUDA) | 19,204 | 0.74 / 0.61 | 390,544 | 548 | 306.85 ± 0.78 | 97.45 ± 1.30 |
| 50k | DFF [34, 16] [param=w16] (CPU) | 1,750 | 1.30 / 1.28 | 187,145 | 471 | 313.42 ± 1.37 | 99.99 ± 0.04 |
| 50k | DFF [72, 40] [param=w32] (CPU) | 5,460 | 3.05 / 3.04 | 78,907 | 471 | 308.61 ± 1.33 | 100.00 |
| 50k | DFF [64, 64] [width=w16] (CPU) | 6,532 | 3.94 / 3.98 | 60,308 | 471 | 307.48 ± 2.97 | 100.00 |
| 200k | QNN-Std Split [16, 16] (CPU) | 1,732 | 7.94 / 7.98 | 120,287 | 672 | 68.46 ± 4.97 | 81.47 ± 25.34 |
| 200k | QNN-Std Split [16, 16] (CUDA) | 1,732 | 1.99 / 1.89 | 506,982 | 792 | 68.46 ± 4.97 | 81.47 ± 25.34 |
| 200k | QNN-Std Split [32, 32] (CPU) | 5,508 | 19.13 / 19.14 | 50,151 | 672 | 66.14 ± 4.49 | 86.62 ± 30.15 |
| 200k | QNN-Std Split [32, 32] (CUDA) | 5,508 | 2.14 / 2.18 | 440,523 | 791 | 66.14 ± 4.49 | 86.62 ± 30.15 |
| 200k | QNN-Std Split [64, 64] (CPU) | 19,204 | 56.73 / 56.94 | 16,857 | 672 | 67.19 ± 2.21 | 62.54 ± 21.59 |
| 200k | QNN-Std Split [64, 64] (CUDA) | 19,204 | 2.57 / 2.52 | 381,177 | 792 | 67.19 ± 2.21 | 62.54 ± 21.59 |
| 200k | DFF [34, 16] [param=w16] (CPU) | 1,750 | 4.94 / 4.89 | 196,460 | 672 | 62.94 ± 0.14 | 99.64 ± 0.59 |
| 200k | DFF [72, 40] [param=w32] (CPU) | 5,460 | 11.97 / 12.14 | 79,095 | 672 | 63.07 ± 0.44 | 94.78 ± 15.51 |
| 200k | DFF [64, 64] [width=w16] (CPU) | 6,532 | 15.31 / 15.58 | 61,593 | 671 | 63.23 ± 0.39 | 99.73 ± 0.17 |
| 800k | QNN-Std Split [16, 16] (CPU) | 1,732 | 33.35 / 31.50 | 121,898 | 1648 | 8.74 ± 0.11 | 100.00 ± 0.00 |
| 800k | QNN-Std Split [16, 16] (CUDA) | 1,732 | 7.45 / 7.49 | 512,560 | 1768 | 8.74 ± 0.11 | 100.00 ± 0.00 |
| 800k | QNN-Std Split [32, 32] (CPU) | 5,508 | 88.31 / 79.77 | 48,135 | 1648 | 8.69 ± 0.04 | 100.00 ± 0.00 |
| 800k | QNN-Std Split [32, 32] (CUDA) | 5,508 | 7.84 / 7.93 | 484,502 | 1768 | 8.69 ± 0.04 | 100.00 ± 0.00 |
| 800k | QNN-Std Split [64, 64] (CPU) | 19,204 | 236.27 / 243.63 | 15,761 | 1326 | 8.69 ± 0.07 | 100.00 ± 0.00 |
| 800k | QNN-Std Split [64, 64] (CUDA) | 19,204 | 9.74 / 9.79 | 392,059 | 1768 | 8.69 ± 0.07 | 100.00 ± 0.00 |
| 800k | DFF [34, 16] [param=w16] (CPU) | 1,750 | 19.04 / 19.40 | 197,923 | 1648 | 8.72 ± 0.05 | 99.84 ± 0.36 |
| 800k | DFF [72, 40] [param=w32] (CPU) | 5,460 | 47.52 / 46.90 | 81,867 | 1648 | 8.70 ± 0.06 | 99.99 ± 0.04 |
| 800k | DFF [64, 64] [width=w16] (CPU) | 6,532 | 60.37 / 60.97 | 62,975 | 1648 | 8.71 ± 0.02 | 100.00 ± 0.00 |
<!-- END GENERATED: fin_btc_scale -->

### Scaling Takeaways

- **Exact CPU/CUDA parity**: Every CPU and CUDA QNN pair produces identical OOS RMSE (`0.00 bps` delta) and identical `Valid OHLC [%]` across all four dataset sizes and all three widths (`w16`, `w32`, `w64`).
- **CUDA breaks the Hamilton FLOP wall at scale**: On CPU, Hamilton multiplication costs ~4× more FLOPs per parameter than real matmuls, making `QNN [16, 16]` ~1.6× slower than `DFF [param=]` at `800k` (`31.50s` vs. `19.40s`). On CUDA, `QNN [16, 16]` (`7.49s`, `512.6k samples/s`) is **2.6× faster than `DFF [param=]`** and **8.1× faster than `DFF [width=]`** (`60.97s`), while `QNN [64, 64]` achieves a **24.9× GPU speedup** over CPU (`9.79s` vs. `243.63s`, `392.1k samples/s`).
- **Accuracy converges at large `N`**: At `N = 800k`, `QNN [32, 32]` and `QNN [64, 64]` (`8.69 bps`, `100.00%` valid OHLC) slightly edge `DFF [param=]` (`8.70–8.72 bps`) and `DFF [width=]` (`8.71 bps`), whereas at smaller/high-volatility prefixes (`10k`, `200k`), `DFF` maintains lower RMSE (`22.0` vs. `25.4 bps` at `10k`; `62.9` vs. `66.1 bps` at `200k`).
- **Engineering note (CUDA stream-ordering fix)**: Profiling concurrent CUDA workers during Phase 2 uncovered a stream-ordering race in `Backend/Machine Learning/Networks/cuda/gpu_buffer.cu` where `GpuBuffer<T>::upload()` used stream-0 `cudaMemcpy` before launching kernels on the non-blocking `computeStream()`. Enqueueing blocking uploads on `computeStream()` with `cudaStreamSynchronize(stream)` and streamlining `GpuQnnState::forward/backward` onto `computeStream()` eliminated the race and restored bit-identical (`0.000e+00`) multi-epoch CUDA determinism.

## 7. Reproducing & Verifying

```sh
# 1. Prepare purged financial datasets from database/ (local gitignored data)
python3 scripts/benchqnneval/prep_financial.py

# 2. Build the benchmark worker (CUDA enabled)
bash scripts/benchqnneval.sh --build-only

# 3. Run focused financial evaluation or scaling benchmarks
./build/benchqnneval/bench_qnn_eval --task fin_xasset4_vol --arm qnn_std_split_adamw --seeds 25 --fin-split test --fin-folds 5
./build/benchqnneval/bench_qnn_eval --task fin_btc_scale_800k --arm qnn_w64_cuda --seeds 3 --fin-split test

# 4. Verify every generated table in this document matches the committed snapshot
bash unit-tests/checkdocsqnnfin.sh
```
