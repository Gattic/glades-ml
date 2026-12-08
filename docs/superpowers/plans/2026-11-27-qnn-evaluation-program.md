# QNN Evaluation Program: P0 + P1 + P2 Datasets, Architectures, Protocol

Status: in progress. Branch `qnn-eval-expansion`, worktree
`.worktrees/qnn-eval-expansion`, base `pants@5f8756927`.

This plan implements, in full, the "next best datasets and architectures"
proposal that followed `docs/qnn-vs-dff.md`. Roadmap id:
`roadmap_a79deaeb92b2`.

## Required outcomes

### Architectures (engine, `TYPE_QNN`)

| ID | Outcome | Config surface (`TrainingConfig::qnn`) |
|---|---|---|
| A0.1 | Imaginary-lane vector readout | `outputReadout = READOUT_VECTOR_PART` |
| A0.2 | Rotor renormalization layer | `normMode = NORM_ROTOR` |
| A0.3 | Quaternion LayerNorm | `normMode = NORM_LAYER` |
| A0.4 | Species/element scalar-lane embedding | `speciesCount > 0` |
| A1.1 | Residual Hamilton connections | `residual = true` |
| A1.2 | Dual-quaternion SE(3)-equivariant layer | `layerMode = LAYER_SE3_DUAL_EQUIVARIANT` |
| A1.3 | Quaternion attention (set/sequence mode) | `tokenCount`, `attentionBlocks`, `tokenReadout` |
| A2.1 | Hamilton low-rank factorization | `lowRank > 0` |
| A2.2 | Cl(3,0) O(3)-equivariant geometric-algebra layer | `layerMode = LAYER_CL3_EQUIVARIANT` |
| A2.3 | CUDA QNN kernels | `device = DEVICE_CUDA` |

Every option is default-off; with all options off the engine must reproduce
the pre-change benchmark metrics bit-for-bit (oracle:
`bash scripts/benchqnnvsdff.sh --tasks all --json`, compared with
`scripts/benchqnnvsdff/compare_results.py`).

That oracle is only meaningful under strict IEEE arithmetic. With GCC's
default `-ffp-contract=fast`, QNN numerics depend on how the compiler fuses
multiply-adds around unrelated code, so `sgd_qnn.cpp` is compiled with
`-ffp-contract=off` and the oracle baseline is the untouched source built
with the same flag. Consequence: the documented baseline / Tier 1 / Tier 2
QNN numbers move once (within seed noise) and are regenerated at closeout.

### Datasets

| ID | Outcome | Source |
|---|---|---|
| D0.1 | Rotation-augmentation ablation on Tier 1/2 | existing synthetic loaders |
| D1.1 | MD17 energy + forces (aspirin, ethanol, malonaldehyde, uracil) | sgdml.org `md17_*.npz` |
| D1.2 | QM9 subset: HOMO-LUMO gap, U0, dipole | QM9 `dsgdb9nsd` xyz |
| D1.3 | Real enantiomer pairs (chirality) | QM9 stereocentres + exact mirror images |
| D2.1 | IMU attitude regression | EuRoC MAV IMU + ground-truth attitude |
| D2.2 | Rigid-body / robotics pose via dual quaternions | synthetic SE(3) + Franka Panda kinematics |
| D2.3 | N-body dynamics rollout + conservation metrics | synthetic, high-accuracy integrator |
| D2.4 | ModelNet10 subset, with/without rotation augmentation | Princeton ModelNet10 |
| D2.5 | Crystallographic point-group symmetry targets | synthetic point-group orbits |

### Protocol

| ID | Outcome |
|---|---|
| P1 | Rotation-augmentation arms for `TYPE_DFF` and `QNN-Std` |
| P2 | Equivariance error under bf16/fp16 (in addition to fp32) |
| P3 | OOD splits defined by geometry, not by index |
| P4 | >= 10 seeds with 95% confidence intervals on OOD claims |
| P5 | Accuracy-vs-compute Pareto: wall-clock and FLOPs/sample |

## Design decisions

1. **One engine.** `sgd_qnn.cpp` is restructured around composable host ops in
   `Backend/Machine Learning/Networks/qnn_ops.h` (transition, activation,
   norm, attention; forward + analytical backward). The legacy standard and
   SO(3)-bilinear kernels are moved verbatim so default numerics do not move.
   Dense networks are the one-token case of the token engine.
2. **Hypercomplex pairs.** Dual quaternions and Cl(3,0) multivectors are both
   "two quaternions over a commutative 2-D ring" `q1 + iota q2` with
   `iota^2 = 0` (dual) or `iota^2 = -1` (Cl(3,0) with `iota` the central
   pseudoscalar). One paired bilinear transition implements both; they differ
   in `iota^2`, in the equivariant linear coupling rule and in the invariant
   norm used by polar activation / normalization.
   - Cl(3,0): `q1 = (scalar, bivector)`, `q2 = (pseudoscalar, vector)`.
     Parity negates `q2`; maps are per-grade scalars, so the layer is
     O(3)-equivariant and enantiomers get exactly equal scalar outputs and
     exactly opposite pseudoscalar outputs.
   - Dual: `q1 = (s_r, omega)`, `q2 = (s_d, v)`; features transform under the
     adjoint action of a unit dual quaternion (twists, Plucker lines, poses
     under frame change). Maps are dual-number scalings per grade.
3. **Token mode.** `tokenCount = N` reinterprets the input row as `N` tokens
   of `Q_in / N` quaternions. Hidden transitions are shared across tokens;
   `attentionBlocks` self-attention sub-layers use Hamilton-product (standard
   mode) or grade-scalar (equivariant mode) Q/K/V projections and the
   rotation-invariant score `Re(q (x) k*)`. `speciesCount > 0` marks the
   scalar lane as a species id (`0` = padding) replaced by a learned scalar.
   Readout is pooled-mean or per-token. Attention is supported for
   `LAYER_STANDARD` and `LAYER_SO3_EQUIVARIANT`.
4. **Parameter blocks.** All trainable arrays (transition weights/biases,
   low-rank factors, attention projections, species table) are enumerated by
   one `TensorQNNState` block list used by the optimizer, gradient clipping,
   persistence, CUDA upload and the gradient-check tests.
5. **CUDA.** A batched forward/backward path in `cuda/gpu_qnn.{h,cu}` for
   dense networks (standard + SO(3)-bilinear transitions, split + polar
   activations); gradients are returned to the host optimizer. Qualified by
   CPU/GPU parity tests, not by bit-identity.
6. **Benchmarks.** The existing harness keeps reproducing the documented
   baseline/Tier 1/Tier 2 tables. The new program uses a layout-driven worker
   `scripts/benchqnneval/` (driver `scripts/benchqnneval.sh`) emitting JSON
   Lines; docs tables are rendered from the committed JSON snapshot and
   verified by `unit-tests/checkdocsqnneval.sh` from `unit-tests/test.sh`.
7. **External data** is fetched by `scripts/benchqnneval/fetch_datasets.sh`
   into the ignored `artifacts/qnn-datasets/` cache with pinned URLs and
   SHA-256 digests, then reduced to small text subsets by stdlib-only Python.
   Raw and derived external data are not committed.

## Non-goals

- No change to the documented baseline/Tier 1/Tier 2 conclusions; the numbers
  are regenerated once for the strict-arithmetic build.
- No state-of-the-art claim on MD17/QM9/ModelNet10: the QNN is trained
  per-sample on small subsets; results are inductive-bias evidence.
- No attention for the paired (dual / Cl(3,0)) modes; no CUDA path for token,
  paired, low-rank or normalized networks.
- 7-DoF absolute inverse kinematics (multi-valued) is not a regression
  target; the robotics tasks are forward kinematics and resolved-rate
  differential IK, both well-posed and frame-equivariant.

## Acceptance gates

1. Pre/post oracle metrics for `--tasks all` are identical with options off
   (both sides built with `-ffp-contract=off`).
2. Every new op passes central finite-difference gradient checks; every
   equivariant mode passes a symmetry test (SO(3), SE(3) adjoint, O(3)).
3. New parameter blocks survive a save/load round trip.
4. CUDA path matches the CPU path within float tolerance.
5. `bash unit-tests/test.sh` exits 0, including both docs checkers.
6. Each dataset outcome has a benchmark task, a JSON snapshot record and a
   documented table rendered from that snapshot.

## Authorization boundaries

- Work stays in the task worktree; no push, merge, or `make install`.
- `make install` + `glades-trainer` rebuild is required after merge because
  `TrainingConfig` layout changes; it is not run from an unmerged branch.
