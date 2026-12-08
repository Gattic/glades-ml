# Repo-Wide JSON Failure Triage & Classification Report

- **Generated (UTC)**: `2026-12-01T10:11:57Z`
- **Repository**: `/home/robert/dev/glades-ml`
- **Total `.json` files scanned**: `3261`
- **Total strict `json.load` failures triaged**: `34` (the 33 remaining failures + `datasets/json/test4.json`)
- **Truncation failures found**: `0`
- **Machine-readable manifest**: `artifacts/json-triage/quarantine_manifest.json` (validated via `json.load`)

## 1. Summary by Cause

| Cause Category | Count | Disposition |
|---|---:|---|
| concatenation (duplicated inner payload) | 2 | Repaired to `artifacts/qnn-datasets/test4_fixed.json`; tracked & `.worktrees` originals quarantined intact |
| concatenation (intentional NDJSON/JSONL) | 17 | Quarantined (exempt intentional NDJSON; 100% lines valid JSON) |
| non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | 15 | Repaired (`[CSV] ` lines stripped, validated via `json.load` under `artifacts/json-triage/repaired/`); originals quarantined intact |
| **Truncation** | **0** | None detected repo-wide |
| **Total** | **34** | **16 repaired (15 `results.json` + `test4.json`), 18 quarantined-only (1 `.worktrees` `test4.json` + 17 intentional NDJSON)** |

## 2. Complete Per-File Triage Table (All 34 Failures)

| # | Path | Bytes | SHA-256 | Lines (JSON / `[CSV]` / Other) | Cause | Action | Repaired Artifact |
|---:|---|---:|---|---|---|---|---|
| 1 | `.worktrees/gpu-session-parity-default-suite/datasets/json/test4.json` | 87,254 | `09f872bd49e0f288` | 1 (0 / 0 / 1) | concatenation (duplicated inner payload) | quarantined | `artifacts/qnn-datasets/test4_fixed.json` |
| 2 | `.worktrees/gpu-session-parity-default-suite/unit-tests/data/qnn_tier2_benchmark.json` | 57,637 | `8c2b6b1538ca2042` | 56 (56 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 3 | `artifacts/qnn-eval/ab/flattenvariant_new_1/results.json` | 198,006 | `79acc5f7011219ed` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/flattenvariant_new_1/results.json` |
| 4 | `artifacts/qnn-eval/ab/flattenvariant_new_2/results.json` | 198,044 | `746fae67453145bd` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/flattenvariant_new_2/results.json` |
| 5 | `artifacts/qnn-eval/ab/flattenvariant_new_3/results.json` | 198,037 | `c892365f4dba43ee` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/flattenvariant_new_3/results.json` |
| 6 | `artifacts/qnn-eval/ab/flattenvariant_old_1/results.json` | 198,012 | `a1276dff32c43064` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/flattenvariant_old_1/results.json` |
| 7 | `artifacts/qnn-eval/ab/flattenvariant_old_2/results.json` | 198,045 | `ac7cc1d7e7b2403a` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/flattenvariant_old_2/results.json` |
| 8 | `artifacts/qnn-eval/ab/flattenvariant_old_3/results.json` | 197,993 | `707a5de6c2f33e41` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/flattenvariant_old_3/results.json` |
| 9 | `artifacts/qnn-eval/ab/new_1/results.json` | 198,004 | `68b9c19d2e3d497c` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/new_1/results.json` |
| 10 | `artifacts/qnn-eval/ab/new_2/results.json` | 198,012 | `2296dccba029e1f3` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/new_2/results.json` |
| 11 | `artifacts/qnn-eval/ab/new_3/results.json` | 198,081 | `29a09bd079e56ed6` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/new_3/results.json` |
| 12 | `artifacts/qnn-eval/ab/old_1/results.json` | 198,024 | `507b4ad01cc88094` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/old_1/results.json` |
| 13 | `artifacts/qnn-eval/ab/old_2/results.json` | 198,081 | `6a3d638d4af6b515` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/old_2/results.json` |
| 14 | `artifacts/qnn-eval/ab/old_3/results.json` | 198,100 | `e8c42457f40142bb` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/ab/old_3/results.json` |
| 15 | `artifacts/qnn-eval/augment/results.json` | 205,851 | `ac52ab4cae092a4c` | 66 (66 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 16 | `artifacts/qnn-eval/augment_final/results.json` | 207,804 | `01e55ddcbf6c9541` | 66 (66 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 17 | `artifacts/qnn-eval/fix_augment/results.json` | 207,792 | `695a0b6943d30da3` | 66 (66 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 18 | `artifacts/qnn-eval/fix_lowrank/results.json` | 16,319 | `bba65a21bec094cd` | 7 (7 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 19 | `artifacts/qnn-eval/fix_scaling/results.json` | 26,261 | `d04d67bff2d1a2f5` | 12 (12 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 20 | `artifacts/qnn-eval/fix_tiers/results.json` | 668,018 | `17dee9710dc50191` | 105 (105 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 21 | `artifacts/qnn-eval/fix_wide/results.json` | 13,347 | `a327cd3af2416b01` | 6 (6 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 22 | `artifacts/qnn-eval/flattenvariant_fix_augment/results.json` | 207,800 | `f23ac8ed65bf17b8` | 66 (66 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 23 | `artifacts/qnn-eval/flattenvariant_fix_lowrank/results.json` | 16,326 | `b8dde68b837cd715` | 7 (7 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 24 | `artifacts/qnn-eval/flattenvariant_fix_scaling/results.json` | 26,226 | `df3bfd2e3bb4f717` | 12 (12 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 25 | `artifacts/qnn-eval/flattenvariant_fix_wide/results.json` | 13,346 | `59b15c6174f3e810` | 6 (6 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 26 | `artifacts/qnn-eval/lowrank_final/results.json` | 16,315 | `9363ca066543579b` | 7 (7 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 27 | `artifacts/qnn-eval/oracle_final/results.json` | 198,050 | `3300f37464b3433a` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/oracle_final/results.json` |
| 28 | `artifacts/qnn-eval/oracle_fpoff_base/results.json` | 197,639 | `ac760aedecc48e30` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/oracle_fpoff_base/results.json` |
| 29 | `artifacts/qnn-eval/oracle_pre/results.json` | 198,059 | `edd1093aa40c1653` | 356 (180 / 176 / 0) | non-JSON content masquerading as .json (interleaved [CSV] stdout + NDJSON) | repaired (original quarantined) | `artifacts/json-triage/repaired/artifacts/qnn-eval/oracle_pre/results.json` |
| 30 | `artifacts/qnn-eval/scaling/results.json` | 26,219 | `552a589bc5040de8` | 12 (12 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 31 | `artifacts/qnn-eval/tiers/results.json` | 681,852 | `5cbb8e32991c72df` | 111 (111 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 32 | `artifacts/qnn-eval/wide/results.json` | 13,344 | `c69f332e7cfdbc23` | 6 (6 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |
| 33 | `datasets/json/test4.json` | 87,254 | `09f872bd49e0f288` | 1 (0 / 0 / 1) | concatenation (duplicated inner payload) | repaired + quarantined original | `artifacts/qnn-datasets/test4_fixed.json` |
| 34 | `unit-tests/data/qnn_tier2_benchmark.json` | 57,637 | `8c2b6b1538ca2042` | 56 (56 / 0 / 0) | concatenation (intentional NDJSON/JSONL) | quarantined (exempt NDJSON) | — |

## 3. Verification Notes

- **15 `[CSV]`-contaminated `artifacts/qnn-eval/.../results.json` files**: Every file contained exactly 356 non-empty lines = 176 `[CSV] +...` C++ loader stdout lines + 180 valid JSON result objects (`0` truncated/corrupted lines). Each repaired copy in `artifacts/json-triage/repaired/` passed strict `json.load` validation with all `180/180` records preserved.
- **17 intentional NDJSON/JSONL files**: `unit-tests/data/qnn_tier2_benchmark.json` (plus its `.worktrees/gpu-session-parity-default-suite/` checkout) and 15 `artifacts/qnn-eval/*/results.json` files have 100% valid JSON objects per line. They are quarantined as exempt NDJSON so `unit-tests/checkdocstier2.sh`, retained experiment artifacts, and the sibling git worktree remain intact.
- **2 duplicated-payload `test4.json` files**: `datasets/json/test4.json` and `.worktrees/gpu-session-parity-default-suite/datasets/json/test4.json` share identical SHA-256 `09f872bd49e0f288`. Their single-copy repair is committed at `artifacts/qnn-datasets/test4_fixed.json` (`43,628` bytes, `10` symbols, `228` records, SHA-256 `91af50caa0745ddf`); the sibling worktree copy is quarantined without dirtying its branch (`ut-gpu-session-parity-default-suite`).
- **Zero truncation**: No truncated JSON files were found across all 3,261 scanned `.json` files.
