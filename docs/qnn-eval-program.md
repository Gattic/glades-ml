# QNN Evaluation Program: Augmented Baselines, Real Data, New Modalities

[`docs/qnn-vs-dff.md`](qnn-vs-dff.md) established where `TYPE_QNN` beats
`TYPE_DFF` on synthetic geometry. This document reports the follow-up
program, which was designed to attack the weak points of that evidence:

1. the baselines never saw a rotated sample;
2. every geometric task was synthetic;
3. only SO(3) was covered: no rigid motions, no parity, no sets or sequences;
4. the QNN had no path to larger widths.

Every table below is rendered from the benchmark JSON by
[`scripts/benchqnneval/render_tables.py`](../scripts/benchqnneval/render_tables.py)
and verified by `bash unit-tests/test.sh docs-qnneval`; harness and protocol
are described in [`scripts/benchqnneval/README.md`](../scripts/benchqnneval/README.md).
Numbers quoted in the text are copied from those tables. The one exception is
the engine timing comparison at the end of section 4, which records a single
A/B measurement against the previous engine.

## Reading the tables

- Values are `mean` ± the half-width of the 95% Student-t interval over the
  seeds stated under each table.
- `id` / `ood` (and other named parts) are separate blocks of one test set
  scored after a single training run. OOD parts are defined by geometry or
  physics (strain energy, size, orientation, motion, reference frame), never
  by row index.
- `+ aug xK` trains on K randomly rotated copies of the training set at the
  same number of epochs; `+ aug xK eq` cuts the epochs by K so the number of
  gradient steps equals the unaugmented arm.
- `Equiv. err` is `max |f(g x) - g f(x)|` over sampled test rows and random
  group elements, in the units of the network output, in fp32 and with
  weights and layer values rounded to fp16 / bf16. `Parity err` is the same
  under improper O(3) elements.
- `Pareto` marks arms that no other arm of the task beats on both the primary
  metric and cost: `time` = wall-clock training time, `FLOPs` = forward
  multiply-adds per sample.
- `Train [s]` was measured while up to twelve workers shared the machine, and
  the `time` marks inherit its noise. All arms were run twice with identical
  results. Between those runs the training time of the 76 `TYPE_DFF` arms,
  whose code was the same in both, changed by -9% to +8% for arms that train
  5 s or longer per seed and by -31% to +46% for shorter ones, and 14 of the
  178 rows got a different `time` mark (46 marks in one run, 56 in the
  other). The tables show the second run. A `time` mark, and any ordering of
  arms whose training times are within a factor of 1.5, is indicative only.
  `FLOPs` marks are computed, not measured, and did not change.

### Limits of this evidence

- **No validation split.** Every arm trains for a fixed number of epochs,
  without early stopping. Learning rates, epochs and widths in the arm tables
  were fixed after single-seed pilots (seed 1000, which is also the first of
  the reported seeds) scored on the same test parts that the tables report.
  This applies to equivariant arms and baselines alike, but the tuning effort
  was neither equal across arms nor logged.
- **What that supports.** Gaps of several times the interval width survive
  this. Differences between arms whose intervals overlap, and rankings among
  arms of the same family, are undecided.
- **Summary cells are selected.** The headline table takes the best arm of
  each kind on the reported metric; its caption states the rule.
- **Seeds.** The seed sets the data draw or subset and the initialization.
  The interval describes that variation only; it does not cover the choice of
  hyper-parameters, split definition or dataset subset size.
- **Small models, small subsets.** Outside the width study of section 4 the
  networks have between 93 and 69,588 parameters and train on at most 2,048
  rows before augmentation. The real-data numbers show how an inductive bias
  behaves at that scale; they are not competitive results for those datasets.

## Headline

<!-- BEGIN GENERATED: summary -->
| Task | Primary metric | Best equivariant QNN, no augmentation | Best baseline, no augmentation | Best baseline, augmented | Best baseline vs equivariant |
|---|---|---|---|---|---:|
| SO(3) vector rotation (OOD) | `rmse` (lower is better) | `0.0888` ± `0.0124` (`QNN-SO3-Equiv [8]`) | `0.8057` ± `0.0497` (`QNN-Std [8]`) | `0.5010` ± `0.0171` (`DFF [width=] [32] + aug x32`) | `5.6x` error |
| Quaternion composition (OOD) | `rmse` (lower is better) | `0.0053` ± `0.0017` (`QNN-SO3-Equiv [6]`) | `0.6469` ± `0.0509` (`QNN-Std [6]`) | `0.0611` ± `0.0047` (`DFF [width=] [24] + aug x32`) | `11.5x` error |
| H2O PES + force (OOD) | `rmse` (lower is better) | `0.0246` ± `0.0050` (`QNN-SO3-Equiv [8, 6]`) | `1.409` ± `0.1170` (`QNN-Std [8, 6]`) | `0.4512` ± `0.0339` (`QNN-Std [8, 6] + aug x8`) | `18.4x` error |
| Kepler energy + LRL vector (OOD) | `rmse` (lower is better) | `0.0078` ± `0.0023` (`QNN-SO3-Equiv [8, 6]`) | `0.3603` ± `0.0253` (`QNN-Std [8, 6]`) | `0.0632` ± `0.0036` (`DFF [width=] [32, 24] + aug x32`) | `8.1x` error |
| Slater-Koster p-p overlap (OOD) | `rmse` (lower is better) | `0.0363` ± `0.0071` (`QNN-SO3-Equiv [8, 6]`) | `0.6001` ± `0.0412` (`QNN-Std [8, 6]`) | `0.2055` ± `0.0291` (`DFF [width=] [32, 24] + aug x32`) | `5.7x` error |
| Molecular chirality, 3 classes (OOD) | `acc_pct` (higher is better) | `100.0` ± `0` (`QNN-SO3-Equiv [8]`) | `51.46` ± `2.685` (`QNN-Std [8]`) | `100.0` ± `0` (`DFF [width=] [32] + aug x32`) | `+0.0` points |
| MD17 ethanol: energy + forces | `ood_vec_mae` (lower is better) | `8.150` ± `0.3995` (`QNN-SO3-Equiv [48, 48]`) | `24.76` ± `0.1762` (`DFF [param=] [64, 64]`) | `20.12` ± `0.0712` (`QNN-Std [48, 48] + aug x8 eq`) | `2.5x` error |
| MD17 malonaldehyde: energy + forces | `ood_vec_mae` (lower is better) | `11.69` ± `1.117` (`QNN-SO3-Equiv [48, 48]`) | `27.65` ± `0.3444` (`DFF [param=] [64, 64]`) | `21.19` ± `0.1706` (`QNN-Std [48, 48] + aug x8 eq`) | `1.8x` error |
| MD17 uracil: energy + forces | `ood_vec_mae` (lower is better) | `11.55` ± `0.7132` (`QNN-SO3-Equiv [48, 48]`) | `17.13` ± `0.4513` (`DFF [width=] [192, 192]`) | `20.29` ± `0.2681` (`QNN-Std [48, 48] + aug x8 eq`) | `1.5x` error |
| MD17 aspirin: energy + forces | `ood_vec_mae` (lower is better) | `21.90` ± `0.3524` (`QNN-SO3-Equiv [48, 48]`) | `25.23` ± `0.1464` (`QNN-Std [48, 48]`) | `19.37` ± `0.1256` (`QNN-Std [48, 48] + aug x8 eq`) | `0.9x` error |
| QM9: dipole, HOMO-LUMO gap, atomization energy | `ood_rmse` (lower is better) | `0.5467` ± `0.0304` (`QNN-SO3-Equiv attention, atom tokens [12, 12]`) | `0.8024` ± `0.0392` (`QNN-Std attention, atom tokens [12, 12]`) | `0.7318` ± `0.0332` (`QNN-Std attention [12, 12] + aug x4 eq`) | `1.3x` error |
| QM9 stereocentre handedness | `rot_sign_acc_pct` (higher is better) | `100.0` ± `0` (`QNN-Cl(3,0) O(3)-equivariant [8, 8]`) | `64.12` ± `3.870` (`DFF [width=] [32, 32]`) | `99.80` ± `0.1411` (`DFF [width=] [32, 32] + aug x8`) | `-0.2` points |
| BROAD inertial attitude increment | `ood_rot_angle_deg` (lower is better) | `3.136` ± `0.2026` (`QNN-SO3-Equiv [12, 12]`) | `1.712` ± `0.0709` (`Plain gyro integration (not learned)`) | `21.66` ± `0.8826` (`DFF [width=] [48, 48] + aug x8 eq`) | `0.5x` error |
| ModelNet10 point clouds (32 points) | `rotated_acc_pct` (higher is better) | `36.85` ± `2.719` (`QNN-SO3-Equiv, 2 attention blocks [16, 16]`) | `16.00` ± `1.317` (`DFF flat (radius-sorted points) [128, 64]`) | `15.85` ± `1.870` (`DFF flat [128, 64] + aug x8 eq`) | `-20.9` points |
| SE(3) transform of a Plucker line | `ood_rmse` (lower is better) | `0.0035` ± `9.6e-04` (`QNN dual-quaternion SE(3)-equivariant`) | `0.2471` ± `0.0083` (`QNN-Std`) | `0.0955` ± `0.0040` (`DFF [width=] + SE(3) aug x8`) | `26.9x` error |
| SE(3) pose composition | `ood_rmse` (lower is better) | `0.0023` ± `6.7e-04` (`QNN dual-quaternion SE(3)-equivariant`) | `0.0689` ± `0.0028` (`QNN-Std`) | `0.0175` ± `7.3e-04` (`DFF [width=] + SE(3) aug x8`) | `7.7x` error |
| Franka Panda forward kinematics (product of exponentials) | `ood_trans_err_mm` (lower is better) | `68.61` ± `9.406` (`QNN dual-quaternion SE(3)-equivariant`) | `2063` ± `51.80` (`QNN-Std`) | `1680` ± `50.51` (`QNN-Std + SE(3) aug x8 eq`) | `24.5x` error |
| Franka Panda resolved-rate inverse kinematics | `ood_rmse` (lower is better) | `0.5036` ± `0.0233` (`QNN dual-quaternion SE(3)-equivariant`) | `1.450` ± `0.0387` (`DFF [width=]`) | `0.9601` ± `0.0220` (`QNN-Std + SE(3) aug x8 eq`) | `1.9x` error |
| Three-body dynamics: one step and 40-step rollout | `ood_rmse` (lower is better) | `0.3636` ± `0.2792` (`QNN-SO3-Equiv [16, 16], vector readout`) | `1.136` ± `0.1744` (`QNN-Std [16, 16]`) | `0.3884` ± `0.2401` (`QNN-Std [16, 16] + aug x8 eq`) | `1.1x` error |
| Crystal system from lattice vectors (7 classes) | `improper_acc_pct` (higher is better) | `84.57` ± `2.278` (`QNN-Cl(3,0) O(3)-equivariant [16, 16]`) | `15.11` ± `1.043` (`DFF [width=] [64, 64]`) | `14.71` ± `0.8061` (`DFF [width=] [64, 64] + aug x8 eq`) | `-69.5` points |

Mean ± 95% CI over the seeds of each task. Each cell is the best arm of its kind, chosen on the reported metric itself, so the table is a description of the runs and not a test. The equivariant column only admits arms trained without augmentation; the baseline columns admit every baseline arm, including the non-learned references and the arms with up to 32 times more gradient steps. The last column compares the better of the two baseline cells with the equivariant cell: an error ratio above `1.0x` (or a negative point difference) means the equivariant arm is ahead, a ratio below `1.0x` (or a positive difference) means a baseline is ahead.
<!-- END GENERATED: summary -->

What the runs support:

- **Equivariance beats rotation augmentation on the synthetic regression
  tasks.** The unaugmented equivariant network has `5.6x` to `18.4x` lower
  OOD error than the best augmented baseline on the five regression tasks of
  section 1, although that baseline took up to 32 times more gradient steps.
- **Rigid-motion structure pays off when the frame is displaced.** The
  dual-quaternion arms have `26.9x` and `7.7x` lower OOD error than the best
  augmented baseline on the two SE(3) tasks and `24.5x` lower translation
  error on Franka forward kinematics.
- **On real molecular data the advantage is smaller.** OOD force error is
  `2.5x`, `1.8x` and `1.5x` lower on the three smaller MD17 molecules and the
  QM9 property error `1.3x` lower.

What they do not support:

- **The equivariant arm is behind on two tasks.** On MD17 aspirin an
  augmented standard quaternion network has the lower OOD force error
  (`0.9x`). On the inertial task, plain integration of the gyroscope, which
  is not learned, has about half the OOD error of the best network (`0.5x`).
- **Augmentation closes the gap on handedness.** An augmented `TYPE_DFF`
  reaches `100.0%` on the synthetic chirality task and `99.80%` on QM9
  stereocentres.
- **Three-body dynamics is undecided** on one-step error (`1.1x`, with
  intervals that overlap almost completely).
- **Absolute accuracy is far from specialised models.** On MD17, QM9 and
  ModelNet10 every arm is an order of magnitude or more away from published
  results for those datasets, and the kinematics tasks have exact closed
  forms. Sections 2 and 3 give the figures.
- **Exact equivariance is a float32 property.** Rounding to bf16 raises the
  symmetry error of the equivariant arms by about four orders of magnitude
  (section 1).
- **Wider networks were not shown to be better** (section 4).

## Engine options added by the program

All options live in `TrainingConfig::qnn` (`QuaternionConfig` in
`Backend/Machine Learning/Networks/training_config.h`) and default to the
previous behaviour.

| Option | Values | Effect |
|---|---|---|
| `outputReadout` | `READOUT_VECTOR_PART` (new) | Three outputs per output quaternion, read from the `(i, j, k)` lanes: a pure 3D vector. |
| `layerMode` | `LAYER_SE3_DUAL_EQUIVARIANT` (new) | Dual-quaternion bilinear transition, equivariant to the SE(3) adjoint action. Nodes are quaternion pairs. |
| `layerMode` | `LAYER_CL3_EQUIVARIANT` (new) | Cl(3,0) geometric-product transition, equivariant to O(3) including parity. Nodes are quaternion pairs. |
| `normMode` | `NORM_NONE`, `NORM_ROTOR`, `NORM_LAYER` | Hidden-layer normalization: unit-norm projection of every node, or division by the RMS node norm of the layer. |
| `residual` | `false`, `true` | Adds the layer input to the layer output where a hidden transition keeps the width. |
| `lowRank` | `0` (off) or a rank | `LAYER_STANDARD` only: transition weights factored as `W = U (x) V`. |
| `speciesCount` | `0` (off) or a count | The real lane of each input quaternion is a species id replaced by a learned scalar. |
| `tokenCount`, `tokenReadout` | `0`/`1` (dense) or a count; `TOKEN_READOUT_POOLED_MEAN`, `TOKEN_READOUT_PER_TOKEN` | Treats the input row as tokens that share the hidden transitions. |
| `attentionBlocks` | `0` (off) or a count | Self-attention sub-layers in token mode, for `LAYER_STANDARD` and `LAYER_SO3_EQUIVARIANT`. |
| `evalPrecision` | `EVAL_FP32`, `EVAL_FP16`, `EVAL_BF16` | Test-time probe: rounds parameters and layer values to the given storage precision. |
| `device` | `DEVICE_CPU`, `DEVICE_CUDA` | Batched CUDA forward/backward for dense standard and SO(3) networks; the optimizer stays on the host. |

## 1. Rotation-augmentation ablation (P0)

The six OOD tasks of Tier 1 / Tier 2, rerun with rotation-augmented
baselines. `QNN-SO3-Equiv + aug x8` is the control: augmentation cannot add
information to an exactly equivariant network, so its gain measures the
extra gradient steps alone.

### SO(3) vector rotation (OOD)

<!-- BEGIN GENERATED: aug_so3_rot_ood -->
| Model | OOD RMSE | vector angle [deg] | R^2 | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [8]` | `0.0888` ± `0.0124` | `6.042` ± `1.169` | `0.9699` ± `0.0080` | 123 | 709 | `0.1654` | time, FLOPs | `3.4e-07` | `1.1e-03` | `9.2e-03` |
| `QNN-SO3-Equiv [8] + aug x8` | `0.1020` ± `0.0377` | `5.631` ± `2.709` | `0.9525` ± `0.0320` | 123 | 709 | `1.018` | - | `3.5e-07` | `1.1e-03` | `8.9e-03` |
| `QNN-Std [8]` | `0.8057` ± `0.0497` | `89.12` ± `3.520` | `-1.409` ± `0.2805` | 132 | 832 | `0.1320` | - | `2.0e+00` | `2.0e+00` | `2.0e+00` |
| `QNN-Std [8] + aug x8` | `0.6919` ± `0.0253` | `77.43` ± `4.033` | `-0.7715` ± `0.1318` | 132 | 832 | `1.053` | - | `1.7e+00` | `1.7e+00` | `1.7e+00` |
| `QNN-Std [8] + aug x8 eq` | `0.6825` ± `0.0308` | `79.78` ± `3.438` | `-0.7263` ± `0.1611` | 132 | 832 | `0.1244` | time | `1.6e+00` | `1.6e+00` | `1.6e+00` |
| `DFF [width=] [32]` | `0.8126` ± `0.0609` | `89.84` ± `2.353` | `-1.454` ± `0.3360` | 420 | 804 | `0.1528` | - | `2.4e+00` | - | - |
| `DFF [width=] [32] + aug x8` | `0.6088` ± `0.0351` | `61.05` ± `4.141` | `-0.3769` ± `0.1618` | 420 | 804 | `1.265` | - | `2.4e+00` | - | - |
| `DFF [width=] [32] + aug x8 eq` | `0.6662` ± `0.0410` | `69.37` ± `2.970` | `-0.6480` ± `0.1963` | 420 | 804 | `0.1541` | time | `2.1e+00` | - | - |
| `DFF [width=] [32] + aug x32` | `0.5010` ± `0.0171` | `50.62` ± `1.980` | `0.0725` ± `0.0540` | 420 | 804 | `5.132` | - | `1.5e+00` | - | - |
| `DFF [param=] [10]` | `0.9082` ± `0.0452` | `95.04` ± `2.749` | `-2.055` ± `0.2809` | 134 | 254 | `0.1034` | time | `2.9e+00` | - | - |
| `DFF [param=] [10] + aug x8` | `0.6691` ± `0.0277` | `69.74` ± `2.876` | `-0.6565` ± `0.1265` | 134 | 254 | `0.8592` | FLOPs | `1.9e+00` | - | - |

10 seeds, 128 train / 256 test rows; mean ± 95% CI (Student t). Split: loadSO3Rotation(oodHemisphereAndAngle): test on the held-out hemisphere and rotation-angle range. Pareto marks arms not dominated in (train time, rmse) and (forward FLOPs, rmse).
<!-- END GENERATED: aug_so3_rot_ood -->

### Quaternion composition (OOD)

<!-- BEGIN GENERATED: aug_so3_comp_ood -->
| Model | OOD RMSE | vector angle [deg] | R^2 | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [6]` | `0.0053` ± `0.0017` | `0.3126` ± `0.1500` | `0.9998` ± `9.5e-05` | 93 | 539 | `0.1165` | time | `2.9e-07` | `7.1e-04` | `5.2e-03` |
| `QNN-SO3-Equiv [6] + aug x8` | `0.0026` ± `0.0017` | `0.1185` ± `0.1029` | `0.9999` ± `5.7e-05` | 93 | 539 | `0.9212` | time, FLOPs | `2.6e-07` | `7.9e-04` | `5.9e-03` |
| `QNN-Std [6]` | `0.6469` ± `0.0509` | `63.97` ± `6.048` | `-1.047` ± `0.3294` | 100 | 624 | `0.1176` | - | `1.7e+00` | `1.7e+00` | `1.7e+00` |
| `QNN-Std [6] + aug x8` | `0.3142` ± `0.0335` | `30.23` ± `4.512` | `0.5131` ± `0.0996` | 100 | 624 | `0.9295` | - | `7.3e-01` | `7.3e-01` | `7.3e-01` |
| `QNN-Std [6] + aug x8 eq` | `0.3215` ± `0.0314` | `31.52` ± `5.132` | `0.4919` ± `0.0970` | 100 | 624 | `0.1178` | - | `7.8e-01` | `7.8e-01` | `7.8e-01` |
| `DFF [width=] [24]` | `0.7792` ± `0.0466` | `93.90` ± `7.400` | `-1.964` ± `0.3695` | 316 | 604 | `0.1949` | - | `2.1e+00` | - | - |
| `DFF [width=] [24] + aug x8` | `0.0753` ± `0.0050` | `6.145` ± `0.6491` | `0.9724` ± `0.0037` | 316 | 604 | `1.221` | - | `3.0e-01` | - | - |
| `DFF [width=] [24] + aug x8 eq` | `0.2178` ± `0.0430` | `19.87` ± `4.897` | `0.7563` ± `0.0946` | 316 | 604 | `0.1320` | - | `6.6e-01` | - | - |
| `DFF [width=] [24] + aug x32` | `0.0611` ± `0.0047` | `4.968` ± `0.5169` | `0.9817` ± `0.0031` | 316 | 604 | `4.532` | - | `2.7e-01` | - | - |
| `DFF [param=] [8]` | `0.8238` ± `0.0624` | `100.5` ± `4.022` | `-2.317` ± `0.5036` | 108 | 204 | `0.0976` | time | `1.8e+00` | - | - |
| `DFF [param=] [8] + aug x8` | `0.2728` ± `0.0151` | `24.86` ± `1.951` | `0.6381` ± `0.0376` | 108 | 204 | `0.7893` | FLOPs | `7.7e-01` | - | - |

10 seeds, 128 train / 256 test rows; mean ± 95% CI (Student t). Split: loadSO3Composition(oodRotatedFrame): test in the opposite reference frame. Pareto marks arms not dominated in (train time, rmse) and (forward FLOPs, rmse).
<!-- END GENERATED: aug_so3_comp_ood -->

### H2O potential energy + force (OOD)

<!-- BEGIN GENERATED: aug_mol_pes_ood -->
| Model | OOD RMSE | vector angle [deg] | R^2 | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [8, 6]` | `0.0246` ± `0.0050` | `2.055` ± `0.5243` | `0.9982` ± `7.2e-04` | 325 | 1,667 | `0.3293` | time | `1.4e-06` | `3.7e-03` | `2.7e-02` |
| `QNN-SO3-Equiv [8, 6] + aug x8` | `0.0142` ± `0.0040` | `1.079` ± `0.3966` | `0.9993` ± `3.7e-04` | 325 | 1,667 | `2.321` | time, FLOPs | `1.4e-06` | `3.6e-03` | `2.8e-02` |
| `QNN-Std [8, 6]` | `1.409` ± `0.1170` | `80.89` ± `1.663` | `-4.691` ± `0.9609` | 340 | 2,352 | `0.3769` | - | `4.4e+00` | `4.4e+00` | `4.4e+00` |
| `QNN-Std [8, 6] + aug x8` | `0.4512` ± `0.0339` | `45.63` ± `5.301` | `0.4192` ± `0.0836` | 340 | 2,352 | `2.323` | - | `1.0e+00` | `1.0e+00` | `1.0e+00` |
| `QNN-Std [8, 6] + aug x8 eq` | `0.5435` ± `0.0321` | `66.60` ± `10.39` | `0.1593` ± `0.0965` | 340 | 2,352 | `0.3845` | - | `7.8e-01` | `7.8e-01` | `7.8e-01` |
| `DFF [width=] [32, 24]` | `1.716` ± `0.0577` | `85.38` ± `1.842` | `-7.338` ± `0.4661` | 1,180 | 2,300 | `0.4364` | - | `6.8e+00` | - | - |
| `DFF [width=] [32, 24] + aug x8` | `0.5108` ± `0.0264` | `54.54` ± `7.531` | `0.2566` ± `0.0868` | 1,180 | 2,300 | `3.598` | - | `1.3e+00` | - | - |
| `DFF [width=] [32, 24] + aug x8 eq` | `0.5806` ± `0.0083` | `78.82` ± `4.721` | `0.0452` ± `0.0351` | 1,180 | 2,300 | `0.3974` | - | `5.6e-01` | - | - |
| `DFF [width=] [32, 24] + aug x32` | `0.4681` ± `0.0898` | `57.91` ± `19.30` | `0.3338` ± `0.2432` | 1,180 | 2,300 | `12.99` | - | `7.1e-01` | - | - |
| `DFF [param=] [14, 11]` | `1.719` ± `0.0812` | `86.20` ± `2.145` | `-7.413` ± `0.9066` | 339 | 649 | `0.2280` | time | `6.7e+00` | - | - |
| `DFF [param=] [14, 11] + aug x8` | `0.5351` ± `0.0127` | `58.53` ± `2.231` | `0.1881` ± `0.0469` | 339 | 649 | `1.854` | FLOPs | `1.4e+00` | - | - |

10 seeds, 192 train / 256 test rows; mean ± 95% CI (Student t). Split: loadMolecularPES(oodOrientation): test on held-out molecular orientations. Pareto marks arms not dominated in (train time, rmse) and (forward FLOPs, rmse).
<!-- END GENERATED: aug_mol_pes_ood -->

### Kepler energy + Laplace-Runge-Lenz vector (OOD)

<!-- BEGIN GENERATED: aug_kepler_ood -->
| Model | OOD RMSE | vector angle [deg] | R^2 | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [8, 6]` | `0.0078` ± `0.0023` | `1.771` ± `0.6830` | `0.9978` ± `0.0012` | 325 | 1,667 | `0.3026` | time | `5.5e-07` | `1.3e-03` | `8.6e-03` |
| `QNN-SO3-Equiv [8, 6] + aug x8` | `0.0048` ± `0.0017` | `1.055` ± `0.4134` | `0.9991` ± `6.6e-04` | 325 | 1,667 | `2.214` | time, FLOPs | `5.3e-07` | `1.1e-03` | `9.8e-03` |
| `QNN-Std [8, 6]` | `0.3603` ± `0.0253` | `82.65` ± `3.198` | `-3.117` ± `0.6008` | 340 | 2,352 | `0.2916` | time | `9.6e-01` | `9.6e-01` | `9.6e-01` |
| `QNN-Std [8, 6] + aug x8` | `0.1174` ± `0.0206` | `38.67` ± `12.93` | `0.5457` ± `0.1708` | 340 | 2,352 | `2.380` | - | `3.1e-01` | `3.1e-01` | `3.1e-01` |
| `QNN-Std [8, 6] + aug x8 eq` | `0.1245` ± `0.0187` | `41.45` ± `12.19` | `0.4970` ± `0.1573` | 340 | 2,352 | `0.3041` | - | `3.0e-01` | `3.0e-01` | `3.1e-01` |
| `DFF [width=] [32, 24]` | `0.6868` ± `0.0394` | `88.58` ± `2.402` | `-13.91` ± `1.723` | 1,180 | 2,300 | `0.4055` | - | `1.9e+00` | - | - |
| `DFF [width=] [32, 24] + aug x8` | `0.0744` ± `0.0023` | `20.11` ± `0.8638` | `0.8261` ± `0.0089` | 1,180 | 2,300 | `3.457` | - | `2.1e-01` | - | - |
| `DFF [width=] [32, 24] + aug x8 eq` | `0.0946` ± `0.0036` | `27.40` ± `1.666` | `0.7179` ± `0.0259` | 1,180 | 2,300 | `0.5674` | - | `2.8e-01` | - | - |
| `DFF [width=] [32, 24] + aug x32` | `0.0632` ± `0.0036` | `16.77` ± `1.870` | `0.8737` ± `0.0154` | 1,180 | 2,300 | `13.47` | - | `1.8e-01` | - | - |
| `DFF [param=] [14, 11]` | `0.6670` ± `0.0455` | `89.00` ± `2.338` | `-13.13` ± `2.046` | 339 | 649 | `0.2507` | time | `1.8e+00` | - | - |
| `DFF [param=] [14, 11] + aug x8` | `0.0954` ± `0.0026` | `27.76` ± `1.200` | `0.7136` ± `0.0185` | 339 | 649 | `1.867` | FLOPs | `3.2e-01` | - | - |

10 seeds, 192 train / 256 test rows; mean ± 95% CI (Student t). Split: loadKeplerOrbit(oodOrbitalPlane): test on held-out orbital-plane inclinations. Pareto marks arms not dominated in (train time, rmse) and (forward FLOPs, rmse).
<!-- END GENERATED: aug_kepler_ood -->

### Slater-Koster p-p overlap (OOD)

<!-- BEGIN GENERATED: aug_slater_ood -->
| Model | OOD RMSE | vector angle [deg] | R^2 | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [8, 6]` | `0.0363` ± `0.0071` | - | `0.9905` ± `0.0035` | 357 | 1,795 | `0.2528` | time | `2.0e-07` | `5.7e-04` | `5.4e-03` |
| `QNN-SO3-Equiv [8, 6] + aug x8` | `0.0212` ± `0.0087` | - | `0.9959` ± `0.0026` | 357 | 1,795 | `1.830` | time, FLOPs | `2.5e-07` | `6.7e-04` | `5.7e-03` |
| `QNN-Std [8, 6]` | `0.6001` ± `0.0412` | - | `-1.521` ± `0.3170` | 369 | 2,608 | `0.2626` | - | `9.9e-01` | `9.9e-01` | `9.9e-01` |
| `QNN-Std [8, 6] + aug x8` | `0.3641` ± `0.0339` | - | `0.0758` ± `0.1274` | 369 | 2,608 | `1.958` | - | `5.2e-01` | `5.2e-01` | `5.2e-01` |
| `QNN-Std [8, 6] + aug x8 eq` | `0.3829` ± `0.0157` | - | `-0.0195` ± `0.0420` | 369 | 2,608 | `0.2337` | time | `1.4e-01` | `1.4e-01` | `1.4e-01` |
| `DFF [width=] [32, 24]` | `0.7774` ± `0.0702` | - | `-3.256` ± `0.7283` | 1,233 | 2,409 | `0.4560` | - | `1.4e+00` | - | - |
| `DFF [width=] [32, 24] + aug x8` | `0.3769` ± `0.0224` | - | `0.0085` ± `0.0969` | 1,233 | 2,409 | `3.202` | - | `9.7e-01` | - | - |
| `DFF [width=] [32, 24] + aug x8 eq` | `0.3868` ± `0.0159` | - | `-0.0392` ± `0.0208` | 1,233 | 2,409 | `0.3981` | - | `1.3e-01` | - | - |
| `DFF [width=] [32, 24] + aug x32` | `0.2055` ± `0.0291` | - | `0.6941` ± `0.0919` | 1,233 | 2,409 | `12.21` | - | `4.4e-01` | - | - |
| `DFF [param=] [14, 11]` | `0.8373` ± `0.0890` | - | `-3.934` ± `0.9141` | 359 | 692 | `0.1950` | time | `1.6e+00` | - | - |
| `DFF [param=] [14, 11] + aug x8` | `0.3971` ± `0.0262` | - | `-0.1137` ± `0.1760` | 359 | 692 | `1.546` | FLOPs | `8.8e-01` | - | - |

10 seeds, 192 train / 256 test rows; mean ± 95% CI (Student t). Split: loadSlaterKosterOrbital(oodOrientation): test on held-out bond orientations. Pareto marks arms not dominated in (train time, rmse) and (forward FLOPs, rmse).
<!-- END GENERATED: aug_slater_ood -->

### Molecular chirality, 3 classes (OOD)

<!-- BEGIN GENERATED: aug_chiral_ood -->
| Model | OOD accuracy [%] | OOD cross-entropy | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [8]` | `100.0` ± `0` | `1.0e-05` ± `9.2e-06` | 225 | 1,151 | `0.1609` | time | `9.7e-11` | `2.2e-07` | `1.9e-06` |
| `QNN-SO3-Equiv [8] + aug x8` | `100.0` ± `0` | `3.6e-06` ± `7.8e-06` | 225 | 1,151 | `1.266` | - | `1.2e-11` | `1.2e-08` | `9.6e-08` |
| `QNN-Std [8]` | `51.46` ± `2.685` | `5.324` ± `0.3373` | 227 | 1,600 | `0.1588` | time | `1.0e+00` | `1.0e+00` | `1.0e+00` |
| `QNN-Std [8] + aug x8` | `96.67` ± `2.757` | `0.1467` ± `0.1237` | 227 | 1,600 | `1.324` | - | `5.8e-01` | `5.9e-01` | `5.8e-01` |
| `QNN-Std [8] + aug x8 eq` | `95.08` ± `3.647` | `0.1318` ± `0.0913` | 227 | 1,600 | `0.1605` | time | `6.4e-01` | `6.4e-01` | `6.3e-01` |
| `DFF [width=] [32]` | `48.50` ± `1.515` | `4.718` ± `0.2693` | 515 | 995 | `0.1798` | - | `1.0e+00` | - | - |
| `DFF [width=] [32] + aug x8` | `99.75` ± `0.2084` | `0.0156` ± `0.0038` | 515 | 995 | `1.478` | - | `1.5e-01` | - | - |
| `DFF [width=] [32] + aug x8 eq` | `98.58` ± `0.6620` | `0.0514` ± `0.0175` | 515 | 995 | `0.2019` | - | `4.5e-01` | - | - |
| `DFF [width=] [32] + aug x32` | `100.0` ± `0` | `0.0082` ± `0.0018` | 515 | 995 | `5.844` | FLOPs | `7.2e-02` | - | - |
| `DFF [param=] [14]` | `48.38` ± `2.332` | `4.615` ± `0.2578` | 227 | 437 | `0.1350` | time | `1.0e+00` | - | - |
| `DFF [param=] [14] + aug x8` | `95.21` ± `1.320` | `0.1683` ± `0.0545` | 227 | 437 | `1.092` | FLOPs | `8.2e-01` | - | - |

10 seeds, 180 train / 240 test rows; mean ± 95% CI (Student t). Split: loadMolecularChirality(oodOrientation): test on held-out molecular orientations. Pareto marks arms not dominated in (train time, acc_pct) and (forward FLOPs, acc_pct).
<!-- END GENERATED: aug_chiral_ood -->

### Findings

1. **Augmentation helps every baseline and does not close the gap on
   regression.** Best augmented baseline against the unaugmented equivariant
   network, OOD RMSE: vector rotation `0.5010` vs `0.0888`, quaternion
   composition `0.0611` vs `0.0053`, H2O `0.4512` vs `0.0246`, Kepler `0.0632`
   vs `0.0078`, Slater-Koster `0.2055` vs `0.0363`.
2. **It does close it for synthetic handedness.** The width-matched
   `TYPE_DFF` goes from `48.50%` to `99.75%` with eight rotated copies and to
   `100.0%` with 32.
3. **Much of the gain needs the extra gradient steps.** On quaternion
   composition the width-matched `TYPE_DFF` has an OOD RMSE of `0.7792`
   without augmentation, `0.2178` with eight copies at an equal number of
   steps and `0.0753` with eight copies and eight times the steps.
4. **Training length alone also helps.** The equivariant control improves
   from `0.0246` to `0.0142` on H2O and from `0.0053` to `0.0026` on
   composition with eight copies, without gaining any information from them.
   Part of what `+ aug x8` buys a baseline is therefore plain training
   length. On vector rotation the control does not improve (`0.0888` vs
   `0.1020`, overlapping intervals).
5. **Augmented baselines stay far from equivariant.** Their symmetry error
   after augmentation is between `7e-02` and `2.4e+00`, against `2.0e-07` to
   `1.4e-06` for the equivariant arms on the regression tasks in fp32.
6. **Reduced precision breaks exactness.** For the equivariant arms on the
   five regression tasks the symmetry error is `6e-04` to `4e-03` in fp16 and
   `5e-03` to `3e-02` in bf16. On H2O the bf16 figure is of the same order as
   the model's own RMSE. The two are not the same statistic (a maximum over
   probes against a root mean square), so this says that the symmetry error
   stops being negligible, not that accuracy is lost.

## 2. Real quantum chemistry (Tier 3)

### MD17: energies and forces

Each atom is one input quaternion `(species, r - centroid)` and one output
quaternion `(E, F)`; the energy is predicted on the scalar lane of every
atom's output, so the energy columns average over those heads. Dense arms use
the fixed atom order of the trajectory; the attention arm shares one
transition across atoms and is permutation-equivariant.

#### Ethanol (9 atoms)

<!-- BEGIN GENERATED: md17_ethanol -->
| Model | E MAE id [kcal/mol] | F MAE id [kcal/mol/A] | E MAE ood [kcal/mol] | F MAE ood [kcal/mol/A] | F angle ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [48, 48]` | `1.596` ± `0.0802` | `5.973` ± `0.4190` | `5.674` ± `0.4311` | `8.150` ± `0.3995` | `19.41` ± `1.262` | 13,032 | 54,501 | `15.09` | time, FLOPs | `1.2e-05` | `4.9e-02` | `3.2e-01` |
| `QNN-SO3-Equiv [48, 48] + residual + LayerNorm` | `1.792` ± `0.0833` | `6.350` ± `0.5467` | `6.443` ± `0.4584` | `8.618` ± `0.7355` | `20.64` ± `1.951` | 13,032 | 55,653 | `15.96` | - | `9.6e-06` | `4.0e-02` | `3.0e-01` |
| `QNN-SO3-Equiv attention, per-atom tokens [16, 16]` | `1.817` ± `0.0351` | `11.28` ± `1.601` | `8.702` ± `0.1445` | `15.01` ± `2.040` | `43.87` ± `6.297` | 4,328 | 208,557 | `25.45` | - | `4.1e-05` | `7.1e-02` | `5.8e-01` |
| `QNN-Std [48, 48]` | `2.353` ± `0.0506` | `21.37` ± `0.1414` | `8.693` ± `0.1503` | `25.55` ± `0.2176` | `73.31` ± `0.3529` | 13,137 | 102,144 | `18.98` | - | `5.6e+00` | `5.6e+00` | `5.6e+00` |
| `QNN-Std [48, 48] + aug x8 eq` | `1.759` ± `0.0344` | `15.09` ± `0.0686` | `8.363` ± `0.1394` | `20.12` ± `0.0712` | `63.58` ± `0.3697` | 13,137 | 102,144 | `18.05` | - | `1.2e+00` | `1.2e+00` | `1.2e+00` |
| `DFF [width=] [192, 192]` | `2.286` ± `0.0744` | `21.87` ± `0.1829` | `8.725` ± `0.1091` | `25.64` ± `0.2064` | `72.76` ± `0.6317` | 51,108 | 101,796 | `51.87` | - | `5.1e+00` | - | - |
| `DFF [width=] [192, 192] + aug x8 eq` | `1.819` ± `0.0406` | `15.61` ± `0.0941` | `8.574` ± `0.1436` | `20.66` ± `0.1519` | `66.10` ± `0.6489` | 51,108 | 101,796 | `49.87` | - | `1.9e+00` | - | - |
| `DFF [param=] [64, 64]` | `2.293` ± `0.0581` | `20.47` ± `0.2038` | `8.780` ± `0.1051` | `24.76` ± `0.1762` | `74.33` ± `0.6325` | 8,868 | 17,572 | `10.02` | time, FLOPs | `4.9e+00` | - | - |

10 seeds, 800 train / 600 test rows; mean ± 95% CI (Student t). Split: frames ranked by potential energy: train and id on the relaxed 60%, ood on the most strained 20%. Pareto marks arms not dominated in (train time, ood_vec_mae) and (forward FLOPs, ood_vec_mae).
<!-- END GENERATED: md17_ethanol -->

#### Malonaldehyde (9 atoms)

<!-- BEGIN GENERATED: md17_malonaldehyde -->
| Model | E MAE id [kcal/mol] | F MAE id [kcal/mol/A] | E MAE ood [kcal/mol] | F MAE ood [kcal/mol/A] | F angle ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [48, 48]` | `1.819` ± `0.0585` | `8.476` ± `0.9733` | `6.737` ± `0.4746` | `11.69` ± `1.117` | `26.12` ± `2.988` | 13,032 | 54,501 | `14.10` | time, FLOPs | `1.5e-05` | `6.8e-02` | `5.2e-01` |
| `QNN-SO3-Equiv [48, 48] + residual + LayerNorm` | `1.900` ± `0.0408` | `9.840` ± `1.333` | `6.650` ± `0.3181` | `13.15` ± `1.684` | `31.08` ± `4.583` | 13,032 | 55,653 | `15.00` | - | `1.5e-05` | `7.0e-02` | `5.0e-01` |
| `QNN-SO3-Equiv attention, per-atom tokens [16, 16]` | `1.792` ± `0.0385` | `12.35` ± `2.000` | `8.731` ± `0.2153` | `16.19` ± `2.519` | `40.79` ± `7.805` | 4,328 | 208,557 | `27.48` | - | `4.6e-05` | `7.5e-02` | `6.4e-01` |
| `QNN-Std [48, 48]` | `2.347` ± `0.0384` | `24.37` ± `0.3345` | `8.764` ± `0.1470` | `28.29` ± `0.2597` | `72.63` ± `0.6700` | 13,137 | 102,144 | `18.49` | - | `5.4e+00` | `5.4e+00` | `5.5e+00` |
| `QNN-Std [48, 48] + aug x8 eq` | `1.747` ± `0.0307` | `16.08` ± `0.1507` | `8.476` ± `0.0893` | `21.19` ± `0.1706` | `57.42` ± `0.6622` | 13,137 | 102,144 | `17.39` | - | `1.2e+00` | `1.2e+00` | `1.2e+00` |
| `DFF [width=] [192, 192]` | `2.275` ± `0.0393` | `24.88` ± `0.2796` | `8.785` ± `0.1437` | `28.47` ± `0.0878` | `73.81` ± `0.4673` | 51,108 | 101,796 | `50.51` | - | `5.2e+00` | - | - |
| `DFF [width=] [192, 192] + aug x8 eq` | `1.815` ± `0.0360` | `16.68` ± `0.1038` | `8.764` ± `0.0994` | `21.91` ± `0.2031` | `60.41` ± `0.8402` | 51,108 | 101,796 | `49.66` | - | `1.7e+00` | - | - |
| `DFF [param=] [64, 64]` | `2.300` ± `0.0490` | `23.38` ± `0.2747` | `8.904` ± `0.1266` | `27.65` ± `0.3444` | `75.88` ± `0.7728` | 8,868 | 17,572 | `9.786` | time, FLOPs | `5.6e+00` | - | - |

10 seeds, 800 train / 600 test rows; mean ± 95% CI (Student t). Split: frames ranked by potential energy: train and id on the relaxed 60%, ood on the most strained 20%. Pareto marks arms not dominated in (train time, ood_vec_mae) and (forward FLOPs, ood_vec_mae).
<!-- END GENERATED: md17_malonaldehyde -->

#### Uracil (12 atoms)

<!-- BEGIN GENERATED: md17_uracil -->
| Model | E MAE id [kcal/mol] | F MAE id [kcal/mol/A] | E MAE ood [kcal/mol] | F MAE ood [kcal/mol/A] | F angle ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [48, 48]` | `2.040` ± `0.0589` | `8.199` ± `0.6649` | `8.047` ± `0.2747` | `11.55` ± `0.7132` | `27.00` ± `1.816` | 14,208 | 59,196 | `15.38` | time, FLOPs | `1.9e-05` | `8.2e-02` | `7.3e-01` |
| `QNN-SO3-Equiv [48, 48] + residual + LayerNorm` | `2.101` ± `0.0797` | `9.063` ± `0.6529` | `7.793` ± `0.3369` | `12.44` ± `0.6703` | `29.60` ± `1.805` | 14,208 | 60,348 | `15.35` | time | `1.8e-05` | `7.9e-02` | `7.3e-01` |
| `QNN-SO3-Equiv attention, per-atom tokens [16, 16]` | `2.256` ± `0.0411` | `15.32` ± `0.9858` | `10.57` ± `0.1495` | `19.68` ± `1.168` | `52.67` ± `5.171` | 4,328 | 296,796 | `34.57` | - | `4.2e-05` | `9.7e-02` | `7.4e-01` |
| `QNN-Std [48, 48]` | `2.407` ± `0.0812` | `16.47` ± `0.4665` | `9.857` ± `0.1315` | `20.34` ± `0.3767` | `48.90` ± `0.9975` | 14,316 | 111,360 | `19.79` | - | `5.2e+00` | `5.2e+00` | `5.2e+00` |
| `QNN-Std [48, 48] + aug x8 eq` | `2.200` ± `0.0412` | `16.12` ± `0.2201` | `10.19` ± `0.0989` | `20.29` ± `0.2681` | `53.15` ± `0.8896` | 14,316 | 111,360 | `18.68` | - | `1.3e+00` | `1.3e+00` | `1.4e+00` |
| `DFF [width=] [192, 192]` | `2.512` ± `0.0739` | `13.44` ± `0.5314` | `10.33` ± `0.2144` | `17.13` ± `0.4513` | `41.21` ± `1.308` | 55,728 | 111,024 | `54.34` | - | `5.3e+00` | - | - |
| `DFF [width=] [192, 192] + aug x8 eq` | `2.309` ± `0.0402` | `17.02` ± `0.1641` | `10.66` ± `0.1523` | `21.22` ± `0.1394` | `57.70` ± `0.3446` | 55,728 | 111,024 | `53.47` | - | `1.8e+00` | - | - |
| `DFF [param=] [64, 64]` | `2.599` ± `0.0695` | `13.38` ± `0.2089` | `10.47` ± `0.1687` | `17.46` ± `0.1633` | `43.09` ± `0.6057` | 10,416 | 20,656 | `11.63` | time, FLOPs | `5.1e+00` | - | - |

10 seeds, 800 train / 600 test rows; mean ± 95% CI (Student t). Split: frames ranked by potential energy: train and id on the relaxed 60%, ood on the most strained 20%. Pareto marks arms not dominated in (train time, ood_vec_mae) and (forward FLOPs, ood_vec_mae).
<!-- END GENERATED: md17_uracil -->

#### Aspirin (21 atoms)

<!-- BEGIN GENERATED: md17_aspirin -->
| Model | E MAE id [kcal/mol] | F MAE id [kcal/mol/A] | E MAE ood [kcal/mol] | F MAE ood [kcal/mol/A] | F angle ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [48, 48]` | `3.542` ± `0.0883` | `18.39` ± `0.3207` | `11.32` ± `0.5379` | `21.90` ± `0.3524` | `64.52` ± `1.731` | 17,736 | 73,281 | `19.84` | time, FLOPs | `9.5e-06` | `3.9e-02` | `3.6e-01` |
| `QNN-SO3-Equiv [48, 48] + residual + LayerNorm` | `3.576` ± `0.1238` | `21.50` ± `0.9247` | `11.70` ± `0.4083` | `25.66` ± `1.160` | `83.47` ± `4.763` | 17,736 | 74,433 | `18.78` | time | `5.0e-06` | `1.7e-02` | `1.5e-01` |
| `QNN-SO3-Equiv attention, per-atom tokens [16, 16]` | `2.889` ± `0.0596` | `18.47` ± `1.034` | `12.52` ± `0.1434` | `22.25` ± `1.291` | `76.57` ± `8.434` | 4,328 | 617,673 | `65.07` | - | `4.1e-05` | `6.6e-02` | `4.4e-01` |
| `QNN-Std [48, 48]` | `3.480` ± `0.0883` | `22.03` ± `0.2161` | `12.29` ± `0.1752` | `25.23` ± `0.1464` | `71.23` ± `0.3073` | 17,853 | 139,008 | `27.36` | - | `6.1e+00` | `6.1e+00` | `6.1e+00` |
| `QNN-Std [48, 48] + aug x8 eq` | `2.932` ± `0.0538` | `16.28` ± `0.1414` | `12.55` ± `0.1555` | `19.37` ± `0.1256` | `54.79` ± `0.5964` | 17,853 | 139,008 | `24.17` | time, FLOPs | `1.4e+00` | `1.4e+00` | `1.5e+00` |
| `DFF [width=] [192, 192]` | `5.294` ± `0.8041` | `34.32` ± `2.486` | `12.24` ± `0.4457` | `37.21` ± `2.566` | `90.09` ± `0.4842` | 69,588 | 138,708 | `65.31` | - | `1.1e+01` | - | - |
| `DFF [width=] [192, 192] + aug x8 eq` | `3.294` ± `0.4357` | `24.53` ± `3.406` | `13.14` ± `1.248` | `27.74` ± `3.210` | `85.62` ± `3.481` | 69,588 | 138,708 | `65.87` | - | `4.2e+00` | - | - |
| `DFF [param=] [64, 64]` | `3.612` ± `0.1412` | `23.35` ± `0.2979` | `12.40` ± `0.2089` | `26.77` ± `0.3291` | `83.23` ± `1.003` | 15,060 | 29,908 | `15.91` | time, FLOPs | `5.5e+00` | - | - |

10 seeds, 800 train / 600 test rows; mean ± 95% CI (Student t). Split: frames ranked by potential energy: train and id on the relaxed 60%, ood on the most strained 20%. Pareto marks arms not dominated in (train time, ood_vec_mae) and (forward FLOPs, ood_vec_mae).
<!-- END GENERATED: md17_aspirin -->

#### Findings

1. **The dense equivariant network has the lowest OOD force error on the
   three smaller molecules and not on aspirin.** Against the best baseline:
   ethanol `8.150` vs `20.12`, malonaldehyde `11.69` vs `21.19`, uracil
   `11.55` vs `17.13`, aspirin `21.90` vs `19.37` (kcal/mol/A). On aspirin the
   best arm is the standard quaternion network with augmentation.
2. **Force directions follow the same pattern.** The OOD force angle of the
   dense equivariant network is `19.41`, `26.12` and `27.00` degrees on the
   smaller molecules, where every baseline is above 41 degrees. On aspirin no
   arm is below 54 degrees, so none of them predicts aspirin forces well.
3. **Energies separate the arms much less than forces do.** In-distribution
   energy errors lie between `1.6` and `3.6` kcal/mol for all arms except the
   wide `TYPE_DFF` on aspirin.
4. **The architecture variants did not help.** Residual connections with
   quaternion LayerNorm are behind the plain dense network on all four
   molecules (clearly on aspirin, `25.66` vs `21.90`; within the intervals on
   the others). The attention arm with per-atom tokens has a quarter to a
   third of the parameters and is behind on forces for the three smaller
   molecules (`15.01`, `16.19`, `19.68`); on aspirin it is level on forces,
   and its in-distribution energy error is one of the two lowest, whose
   intervals overlap.
5. **These are not usable force fields.** The best in-distribution force
   error here is `5.973` kcal/mol/A (ethanol). Models built for this dataset
   report errors more than an order of magnitude lower.
6. **Reduced precision.** The symmetry error of the equivariant arms rises
   from `5e-06` to `5e-05` in fp32 to `2e-02` to `1e-01` in fp16 and `2e-01`
   to `7e-01` in bf16.

### QM9: dipole moment, HOMO-LUMO gap, atomization energy

Molecules are sets of up to 29 atom tokens `(species, r - centroid)` with
padding; targets are the dipole magnitude, the gap and the atomization energy
per atom. The DeepChem mirror of QM9 carries no partial charges, so the
dipole is the scalar magnitude; the equivariant-vector test on real data is
the MD17 force.

<!-- BEGIN GENERATED: qm9_props -->
| Model | mu MAE id [D] | gap MAE id [eV] | U0 MAE id [kcal/mol/atom] | mu MAE ood [D] | gap MAE ood [eV] | U0 MAE ood [kcal/mol/atom] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv attention, atom tokens [12, 12]` | `0.5863` ± `0.0504` | `0.6324` ± `0.0200` | `0.9985` ± `0.0862` | `0.6538` ± `0.0460` | `0.6545` ± `0.0343` | `1.035` ± `0.0939` | 1,719 | 372,211 | `26.71` | time, FLOPs | `1.7e-06` | `3.3e-03` | `3.1e-02` |
| `QNN-SO3-Equiv atom tokens, no attention [12, 12]` | `0.7607` ± `0.0324` | `0.7135` ± `0.0178` | `1.123` ± `0.0510` | `0.8361` ± `0.0312` | `0.7141` ± `0.0284` | `1.134` ± `0.0433` | 855 | 107,151 | `13.89` | time, FLOPs | `1.1e-06` | `2.1e-03` | `1.7e-02` |
| `QNN-Std attention, atom tokens [12, 12]` | `0.9926` ± `0.0482` | `0.8330` ± `0.0260` | `1.433` ± `0.1037` | `1.108` ± `0.0756` | `0.8857` ± `0.0429` | `1.601` ± `0.1102` | 2,601 | 725,572 | `36.85` | - | `1.8e+00` | `1.8e+00` | `1.8e+00` |
| `QNN-Std attention [12, 12] + aug x4 eq` | `0.8729` ± `0.0332` | `0.7761` ± `0.0260` | `1.261` ± `0.0447` | `1.020` ± `0.0492` | `0.8061` ± `0.0323` | `1.286` ± `0.0332` | 2,601 | 725,572 | `36.70` | - | `6.9e-01` | `6.9e-01` | `6.9e-01` |
| `DFF flat [128, 64]` | `1.230` ± `0.0463` | `1.023` ± `0.0410` | `2.664` ± `0.1165` | `1.608` ± `0.2133` | `1.159` ± `0.0809` | `5.676` ± `1.260` | 23,427 | 46,659 | `10.35` | time, FLOPs | `2.6e+00` | - | - |
| `DFF flat [128, 64] + aug x4 eq` | `1.368` ± `0.0964` | `1.122` ± `0.0566` | `2.597` ± `0.1168` | `1.912` ± `0.3728` | `1.214` ± `0.0514` | `5.812` ± `1.185` | 23,427 | 46,659 | `10.26` | time | `2.6e+00` | - | - |

10 seeds, 1000 train / 600 test rows; mean ± 95% CI (Student t). Split: by molecular size: train and id on <= 8 heavy atoms, ood on 9 heavy atoms. Pareto marks arms not dominated in (train time, ood_rmse) and (forward FLOPs, ood_rmse).
<!-- END GENERATED: qm9_props -->

The equivariant attention arm has the lowest error in all six columns. On
the 9-heavy-atom molecules it reaches `0.6538` D, `0.6545` eV and `1.035`
kcal/mol/atom, against `1.020`, `0.8061` and `1.286` for the augmented
standard attention network. Attention matters for the equivariant arm:
without it the in-distribution dipole error rises from `0.5863` to `0.7607`.
The flat `TYPE_DFF` extrapolates worst in size (`5.676` kcal/mol/atom on the
larger molecules). All of these errors are an order of magnitude or more
above published QM9 models, which train on about a hundred times more
molecules; with 1,000 training molecules this table compares inductive
biases, not property predictors.

### QM9 stereocentres: handedness

217,753 tetrahedral carbons in QM9 have four constitutionally different
substituents under a sphere-by-sphere atomic-number ranking; 6,000 are
sampled. The input is the three highest-ranked bond vectors, the target the
signed handedness in the pseudoscalar grade, scored by its sign. Only one
carbon in QM9 has four different *elements* as neighbours, so the ranking has
to look beyond the first sphere.

The label is the handedness under that ranking, which is what the task needs:
it is fixed by the molecular graph and flips under reflection. It equals the
CIP R/S descriptor only for centres where the CIP rules reduce to the
sphere-wise atomic-number comparison (`+1` = R there). The ranking is written
in standard-library Python and was not cross-checked against a CIP
implementation, so the labels should not be read as validated R/S
assignments.

<!-- BEGIN GENERATED: qm9_chirality -->
| Model | held-out [%] | enantiomers of train [%] | held-out, rotated [%] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 | Parity err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-Cl(3,0) O(3)-equivariant [8, 8]` | `100.0` ± `0` | `100.0` ± `0` | `100.0` ± `0` | 283 | 2,232 | `0.6548` | time, FLOPs | `3.2e-07` | `9.3e-04` | `7.0e-03` | `3.0e-07` |
| `QNN-SO3-Equiv [8, 8]` | `99.97` ± `0.0566` | `100.0` ± `0` | `99.97` ± `0.0566` | 566 | 2,698 | `0.6975` | - | `4.2e-07` | `7.8e-04` | `5.1e-03` | `3.7e-02` |
| `QNN-Std [8, 8]` | `99.60` ± `0.3177` | `99.53` ± `0.2450` | `56.95` ± `3.369` | 584 | 4,224 | `0.7373` | - | `2.0e+00` | `2.0e+00` | `2.0e+00` | `2.0e+00` |
| `QNN-Std [8, 8] + aug x8` | `99.62` ± `0.2699` | `99.33` ± `0.2802` | `99.58` ± `0.5335` | 584 | 4,224 | `7.168` | - | `6.1e-01` | `6.1e-01` | `6.1e-01` | `8.3e-01` |
| `DFF [width=] [32, 32]` | `99.62` ± `0.2270` | `99.53` ± `0.1968` | `64.12` ± `3.870` | 2,120 | 4,168 | `1.120` | - | `2.3e+00` | - | - | `2.1e+00` |
| `DFF [width=] [32, 32] + aug x8` | `99.92` ± `0.0864` | `99.75` ± `0.1885` | `99.80` ± `0.1411` | 2,120 | 4,168 | `9.133` | - | `5.8e-01` | - | - | `3.6e-01` |
| `DFF [width=] [32, 32] + aug x8 eq` | `99.80` ± `0.1643` | `99.53` ± `0.2141` | `99.72` ± `0.2141` | 2,120 | 4,168 | `1.152` | - | `4.3e-01` | - | - | `7.2e-01` |

10 seeds, 1200 train / 1200 test rows; mean ± 95% CI (Student t). Split: train and id: highest-ranked bond within 45 deg of +z; mirror: enantiomers of training stereocentres in the same cone; rot: held-out stereocentres in arbitrary orientations. Pareto marks arms not dominated in (train time, rot_sign_acc_pct) and (forward FLOPs, rot_sign_acc_pct).
<!-- END GENERATED: qm9_chirality -->

The Cl(3,0) arm is correct on every test centre in all ten seeds with 283
parameters, and its parity error (`3.0e-07`) shows that mirror images get
opposite outputs by construction. The SO(3) arm reaches `99.97%` but is not
parity-equivariant (`3.7e-02`). Without augmentation the baselines fall to
`56.95%` and `64.12%` on rotated centres. With eight rotated copies they
reach `99.58%` and `99.80%`, and `99.72%` at an equal number of steps. On
this task augmentation gets a baseline to within a fraction of a point, so
what the equivariant arms add is exactness and size, not accuracy.

## 3. New modalities (Tier 4)

### Inertial attitude increment (BROAD)

Eight consecutive gyroscope segments (16 samples at 285.7 Hz each, as
rotors) predict the optical ground-truth attitude increment over the window.
The last row is the non-learned reference: composing the eight rotors.

<!-- BEGIN GENERATED: imu_broad -->
| Model | error id [deg] | error ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [12, 12]` | `0.4663` ± `0.0694` | `3.136` ± `0.2026` | 1,083 | 4,949 | `1.165` | time, FLOPs | `2.5e-07` | `4.8e-04` | `4.7e-03` |
| `QNN-SO3-Equiv [12, 12, 12] + residual + rotor norm` | `0.5399` ± `0.1000` | `3.442` ± `0.3858` | 1,695 | 8,129 | `1.992` | - | `3.0e-06` | `4.7e-04` | `4.0e-03` |
| `QNN-Std [12, 12]` | `3.386` ± `0.4034` | `21.18` ± `0.8095` | 1,108 | 8,256 | `1.246` | - | `3.0e-01` | `3.0e-01` | `3.0e-01` |
| `QNN-Std [12, 12] + aug x8 eq` | `2.754` ± `0.3256` | `32.18` ± `4.237` | 1,108 | 8,256 | `1.483` | - | `2.6e-01` | `2.6e-01` | `2.6e-01` |
| `DFF [width=] [48, 48]` | `4.743` ± `0.2405` | `25.85` ± `1.194` | 4,132 | 8,164 | `2.385` | - | `3.9e-01` | - | - |
| `DFF [width=] [48, 48] + aug x8 eq` | `2.682` ± `0.1555` | `21.66` ± `0.8826` | 4,132 | 8,164 | `2.402` | - | `3.8e-01` | - | - |
| `DFF [param=] [16, 16]` | `5.633` ± `0.2331` | `25.80` ± `0.6994` | 868 | 1,700 | `0.8981` | time, FLOPs | `5.5e-01` | - | - |
| Plain gyro integration (not learned) | `0.5100` | `1.712` | - | - | - | - | - | - | - |

10 seeds, 1200 train / 800 test rows; mean ± 95% CI (Student t). Split: by motion: train on slow-rotation recordings A and B, id on slow-rotation recording C, ood on fast-rotation recordings. Pareto marks arms not dominated in (train time, ood_rot_angle_deg) and (forward FLOPs, ood_rot_angle_deg).
<!-- END GENERATED: imu_broad -->

No network beats the reference where it matters. On slow rotation the
equivariant network (`0.4663` ± `0.0694` degrees) and plain integration
(`0.5100` degrees) are not separated. On fast rotation, which the
networks never saw, plain integration is at `1.712` degrees and the
equivariant network at `3.136`: the network learned something close to rotor
composition and extrapolates worse than the closed form it approximates. The
non-equivariant arms are an order of magnitude further out (`21.18` to
`32.18` degrees). This task shows that the equivariant structure is what
makes the problem learnable at all, and also that learning it is not useful
here.

### ModelNet10 point clouds

32 surface points per shape as tokens `(radius, point)`, 80 training and 20
test shapes per class.

<!-- BEGIN GENERATED: modelnet10 -->
| Model | aligned accuracy [%] | rotated accuracy [%] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv, 2 attention blocks [16, 16]` | `36.85` ± `2.719` | `36.85` ± `2.719` | 4,926 | 1,117,986 | `123.6` | time, FLOPs | `8.2e-07` | `9.7e-04` | `7.9e-03` |
| `QNN-SO3-Equiv, 1 attention block [16, 16]` | `32.85` ± `2.655` | `32.85` ± `2.655` | 3,390 | 655,138 | `79.48` | time, FLOPs | `5.3e-07` | `6.8e-04` | `6.1e-03` |
| `QNN-SO3-Equiv, no attention [16, 16]` | `19.40` ± `0.6486` | `19.40` ± `0.6486` | 1,854 | 192,290 | `34.68` | time, FLOPs | `1.3e-07` | `2.7e-04` | `1.7e-03` |
| `QNN-Std, 1 attention block [16, 16]` | `55.50` ± `2.518` | `15.00` ± `1.080` | 4,938 | 1,356,800 | `117.9` | - | `9.6e-01` | `9.6e-01` | `9.6e-01` |
| `QNN-Std, 1 attention block + aug x8 eq` | `28.40` ± `3.233` | `15.15` ± `1.609` | 4,938 | 1,356,800 | `121.8` | - | `1.8e-01` | `1.8e-01` | `1.8e-01` |
| `DFF flat (radius-sorted points) [128, 64]` | `28.05` ± `1.612` | `16.00` ± `1.317` | 25,418 | 50,634 | `11.22` | time, FLOPs | `1.0e+00` | - | - |
| `DFF flat [128, 64] + aug x8 eq` | `17.15` ± `1.870` | `15.85` ± `1.870` | 25,418 | 50,634 | `11.11` | time | `9.9e-01` | - | - |

10 seeds, 800 train / 400 test rows; mean ± 95% CI (Student t). Split: train on canonical poses; aligned: canonical test poses; rotated: the same test shapes under random SO(3) rotations. Pareto marks arms not dominated in (train time, rotated_acc_pct) and (forward FLOPs, rotated_acc_pct).
<!-- END GENERATED: modelnet10 -->

The result depends on which test pose is asked for. On rotated shapes the
equivariant attention arms reach `36.85%` and `32.85%`, and every baseline
stays between `15.00%` and `16.00%`, against a chance level of 10%. On
shapes in the canonical pose the standard attention network is the best arm
at `55.50%`, 18.65 points above the best equivariant arm, which by
construction scores the same on both parts. Augmentation at an equal number
of steps lowers the standard network's aligned accuracy to `28.40%` without
raising its rotated accuracy. Attention is what carries the equivariant arm:
without it accuracy is `19.40%`. All of this is far below published
point-cloud classifiers, which use about 30 times more points per shape and
the full training set, and the equivariant attention arm takes about 120 s
per run against 11 s for the flat `TYPE_DFF`.

### Rigid motions with dual quaternions

Inputs and outputs are dual quaternions (poses, Plucker lines) that transform
under the adjoint action of a frame change.

#### Transform of a line

<!-- BEGIN GENERATED: se3_line_transform -->
| Model | RMSE id | RMSE ood | vector angle ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN dual-quaternion SE(3)-equivariant` | `0.0034` ± `9.3e-04` | `0.0035` ± `9.6e-04` | `0.3532` ± `0.0907` | 287 | 2,282 | `0.4577` | time, FLOPs | `5.1e-07` | `1.7e-03` | `1.1e-02` |
| `QNN dual-quaternion + residual + rotor norm` | `0.0038` ± `5.1e-04` | `0.0039` ± `5.1e-04` | `0.3313` ± `0.0585` | 287 | 2,474 | `0.4622` | - | `5.2e-07` | `1.9e-03` | `1.3e-02` |
| `QNN-SO3-Equiv (rotation only)` | `0.0044` ± `8.5e-04` | `0.0151` ± `0.0011` | `0.8891` ± `0.1097` | 502 | 2,442 | `0.4736` | - | `1.9e-01` | `1.9e-01` | `1.8e-01` |
| `QNN-Std` | `0.1747` ± `0.0101` | `0.2471` ± `0.0083` | `23.51` ± `1.094` | 520 | 3,712 | `0.7750` | - | `1.0e+00` | `1.0e+00` | `1.0e+00` |
| `QNN-Std + SE(3) aug x8 eq` | `0.1439` ± `0.0045` | `0.1744` ± `0.0054` | `17.14` ± `0.8746` | 520 | 3,712 | `0.5285` | - | `7.2e-01` | `7.2e-01` | `7.2e-01` |
| `DFF [width=]` | `0.2825` ± `0.0084` | `0.3753` ± `0.0118` | `42.18` ± `1.750` | 1,864 | 3,656 | `1.088` | - | `1.6e+00` | - | - |
| `DFF [width=] + SE(3) aug x8 eq` | `0.0924` ± `0.0040` | `0.1150` ± `0.0048` | `11.25` ± `0.5513` | 1,864 | 3,656 | `0.7660` | - | `5.8e-01` | - | - |
| `DFF [width=] + SE(3) aug x8` | `0.0756` ± `0.0041` | `0.0955` ± `0.0040` | `9.283` ± `0.5484` | 1,864 | 3,656 | `6.408` | - | `5.9e-01` | - | - |

10 seeds, 256 train / 512 test rows; mean ± 95% CI (Student t). Split: by reference frame: train and id near the base frame (rotation <= 30 deg, offset <= 0.2), ood in displaced frames (any rotation, offset <= 1). Pareto marks arms not dominated in (train time, ood_rmse) and (forward FLOPs, ood_rmse).
<!-- END GENERATED: se3_line_transform -->

#### Pose composition

<!-- BEGIN GENERATED: se3_pose_compose -->
| Model | RMSE id | RMSE ood | vector angle ood [deg] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN dual-quaternion SE(3)-equivariant` | `0.0021` ± `6.4e-04` | `0.0023` ± `6.7e-04` | `0.2344` ± `0.0838` | 287 | 2,282 | `0.6230` | time, FLOPs | `3.2e-07` | `5.8e-04` | `5.3e-03` |
| `QNN dual-quaternion + residual + rotor norm` | `0.0029` ± `7.3e-04` | `0.0030` ± `7.1e-04` | `0.3883` ± `0.1296` | 287 | 2,474 | `0.6853` | - | `3.1e-07` | `7.1e-04` | `6.0e-03` |
| `QNN-SO3-Equiv (rotation only)` | `0.0024` ± `7.7e-04` | `0.0048` ± `0.0010` | `0.5299` ± `0.1028` | 502 | 2,442 | `0.6663` | - | `6.2e-02` | `6.2e-02` | `6.1e-02` |
| `QNN-Std` | `0.0544` ± `0.0017` | `0.0689` ± `0.0028` | `14.39` ± `0.8898` | 520 | 3,712 | `0.6884` | - | `2.9e-01` | `2.9e-01` | `3.0e-01` |
| `QNN-Std + SE(3) aug x8 eq` | `0.0498` ± `0.0019` | `0.0548` ± `0.0023` | `12.75` ± `0.6768` | 520 | 3,712 | `0.5139` | time | `2.1e-01` | `2.1e-01` | `2.1e-01` |
| `DFF [width=]` | `0.0567` ± `6.8e-04` | `0.0778` ± `0.0019` | `14.96` ± `0.6529` | 1,864 | 3,656 | `0.7458` | - | `3.6e-01` | - | - |
| `DFF [width=] + SE(3) aug x8 eq` | `0.0406` ± `7.3e-04` | `0.0459` ± `0.0016` | `9.507` ± `0.4706` | 1,864 | 3,656 | `0.9764` | - | `1.8e-01` | - | - |
| `DFF [width=] + SE(3) aug x8` | `0.0149` ± `0.0010` | `0.0175` ± `7.3e-04` | `3.398` ± `0.1230` | 1,864 | 3,656 | `6.115` | - | `9.9e-02` | - | - |

10 seeds, 256 train / 512 test rows; mean ± 95% CI (Student t). Split: by reference frame: train and id near the base frame (rotation <= 30 deg, offset <= 0.2), ood in displaced frames (any rotation, offset <= 1). Pareto marks arms not dominated in (train time, ood_rmse) and (forward FLOPs, ood_rmse).
<!-- END GENERATED: se3_pose_compose -->

The dual-quaternion arm does not degrade when the frame is displaced
(`0.0034` and `0.0035` on the line task, `0.0021` and `0.0023` on
composition). The best augmented baseline is at `0.0955` and `0.0175` OOD.
The rotation-only SO(3) arm shows what the translation part is worth: it is
within the interval of the dual arm near the base frame on the line task and
about four times worse in displaced frames (`0.0151`). Residual connections
with rotor normalization did not improve the dual arm on either task.

### Franka Panda kinematics

Forward kinematics as a product of exponentials: the input is the seven joint
motions about the world-frame joint axes of a robot whose base is placed by a
random frame, the target the end-effector displacement. Rotation and
translation errors are those of the predicted displacement.

<!-- BEGIN GENERATED: franka_fk -->
| Model | rotation id [deg] | translation id [mm] | rotation ood [deg] | translation ood [mm] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN dual-quaternion SE(3)-equivariant` | `2.739` ± `0.4333` | `58.10` ± `7.913` | `2.730` ± `0.4429` | `68.61` ± `9.406` | 1,143 | 7,930 | `1.623` | time, FLOPs | `7.3e-07` | `1.9e-03` | `1.5e-02` |
| `QNN dual-quaternion + residual + rotor norm` | `3.255` ± `0.3905` | `67.19` ± `9.013` | `3.268` ± `0.4116` | `78.95` ± `9.950` | 1,143 | 8,314 | `1.939` | - | `7.2e-07` | `2.1e-03` | `1.8e-02` |
| `QNN-SO3-Equiv (rotation only)` | `7.105` ± `0.4491` | `187.6` ± `5.626` | `21.04` ± `1.508` | `753.1` ± `38.11` | 2,150 | 9,434 | `2.261` | - | `9.2e-01` | `9.2e-01` | `9.2e-01` |
| `QNN-Std` | `109.8` ± `2.644` | `1496` ± `40.56` | `123.3` ± `1.653` | `2063` ± `51.80` | 2,184 | 16,640 | `2.425` | - | `2.1e+00` | `2.1e+00` | `2.1e+00` |
| `QNN-Std + SE(3) aug x8 eq` | `73.63` ± `2.635` | `1170` ± `50.67` | `86.13` ± `1.998` | `1680` ± `50.51` | 2,184 | 16,640 | `2.698` | - | `9.8e-01` | `9.8e-01` | `9.8e-01` |
| `DFF [width=]` | `86.88` ± `1.531` | `1317` ± `32.84` | `121.2` ± `1.425` | `2124` ± `67.52` | 8,328 | 16,520 | `4.780` | - | `1.8e+00` | - | - |
| `DFF [width=] + SE(3) aug x8 eq` | `65.91` ± `1.706` | `1263` ± `73.92` | `83.55` ± `1.514` | `1849` ± `70.94` | 8,328 | 16,520 | `4.672` | - | `1.4e+00` | - | - |
| `DFF [width=] + SE(3) aug x8` | `78.77` ± `2.846` | `1699` ± `89.17` | `95.00` ± `1.875` | `2235` ± `89.71` | 8,328 | 16,520 | `37.41` | - | `2.1e+00` | - | - |

10 seeds, 512 train / 512 test rows; mean ± 95% CI (Student t). Split: by reference frame: train and id near the base frame (rotation <= 30 deg, offset <= 0.2), ood in displaced frames (any rotation, offset <= 1). Pareto marks arms not dominated in (train time, ood_trans_err_mm) and (forward FLOPs, ood_trans_err_mm).
<!-- END GENERATED: franka_fk -->

Resolved-rate inverse kinematics: the input is the seven Jacobian columns and
a desired end-effector twist, the target the damped least-squares joint
rates, which are invariant under a frame change. Absolute 7-DoF inverse
kinematics is multi-valued and is not a regression target.

<!-- BEGIN GENERATED: franka_diff_ik -->
| Model | joint-rate MAE id | joint-rate MAE ood | R^2 ood | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN dual-quaternion SE(3)-equivariant` | `0.4950` ± `0.0175` | `0.4893` ± `0.0234` | `0.7442` ± `0.0210` | 1,633 | 11,158 | `2.683` | time, FLOPs | `3.9e-06` | `5.7e-03` | `4.5e-02` |
| `QNN dual-quaternion + residual + rotor norm` | `0.5236` ± `0.0261` | `0.5127` ± `0.0219` | `0.7172` ± `0.0204` | 1,633 | 11,542 | `2.515` | time | `3.2e-06` | `6.8e-03` | `4.8e-02` |
| `QNN-SO3-Equiv (rotation only)` | `0.6155` ± `0.0223` | `1.056` ± `0.0316` | `-0.1211` ± `0.0704` | 2,613 | 11,371 | `2.538` | - | `3.4e+00` | `3.4e+00` | `3.4e+00` |
| `QNN-Std` | `1.341` ± `0.0130` | `1.574` ± `0.0394` | `-1.358` ± `0.1073` | 2,631 | 20,224 | `3.144` | - | `4.9e+00` | `4.9e+00` | `4.9e+00` |
| `QNN-Std + SE(3) aug x8 eq` | `0.9051` ± `0.0102` | `0.9749` ± `0.0143` | `0.0725` ± `0.0266` | 2,631 | 20,224 | `2.882` | - | `2.3e+00` | `2.3e+00` | `2.3e+00` |
| `DFF [width=]` | `1.338` ± `0.0223` | `1.497` ± `0.0327` | `-1.118` ± `0.1154` | 8,775 | 17,415 | `5.427` | - | `4.3e+00` | - | - |
| `DFF [width=] + SE(3) aug x8 eq` | `1.104` ± `0.0239` | `1.171` ± `0.0152` | `-0.3085` ± `0.0284` | 8,775 | 17,415 | `5.280` | - | `3.3e+00` | - | - |
| `DFF [width=] + SE(3) aug x8` | `1.303` ± `0.0184` | `1.374` ± `0.0245` | `-0.7867` ± `0.0434` | 8,775 | 17,415 | `42.20` | - | `3.8e+00` | - | - |

10 seeds, 768 train / 512 test rows; mean ± 95% CI (Student t). Split: by reference frame: train and id near the base frame (rotation <= 30 deg, offset <= 0.2), ood in displaced frames (any rotation, offset <= 1). Pareto marks arms not dominated in (train time, ood_rmse) and (forward FLOPs, ood_rmse).
<!-- END GENERATED: franka_diff_ik -->

Only the dual-quaternion arms learn these maps. In displaced frames forward
kinematics is off by `2.730` degrees and `68.61` mm for the dual arm, by
`21.04` degrees and `753.1` mm for the rotation-only arm, and by more than 80
degrees and more than 1.6 m for every non-equivariant arm, augmented or not.
For the joint rates the dual arm explains `0.7442` of the OOD variance; the
best baseline explains `0.0725`. Both targets have exact closed forms, and
69 mm is not accurate enough to position a manipulator. The tables show
which architectures can pick up SE(3) structure from 512 and 768 samples,
not a kinematics solver.

### Three-body dynamics

A star and two planets; the networks predict the position and velocity
increments over one step through the vector readout. The rollout columns
feed the predictions back for 40 steps on OOD systems and compare with the
Runge-Kutta reference.

<!-- BEGIN GENERATED: nbody_rollout -->
| Model | 1-step RMSE id | 1-step RMSE ood | 40-step position error | energy drift | angular-momentum drift | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-SO3-Equiv [16, 16], vector readout` | `1.151` ± `1.643` | `0.3636` ± `0.2792` | `0.4955` ± `0.1492` | `0.7270` ± `0.7454` | `0.2612` ± `0.1261` | 1,906 | 8,526 | `2.541` | time, FLOPs | `1.5e-06` | `3.7e-03` | `3.0e-02` |
| `QNN-SO3-Equiv [16, 16] + residual + LayerNorm` | `1.137` ± `1.637` | `0.3651` ± `0.2670` | `0.6942` ± `0.3203` | `1.662` ± `1.499` | `0.6539` ± `0.5209` | 1,906 | 8,910 | `2.900` | - | `2.1e-06` | `4.8e-03` | `4.5e-02` |
| `QNN-Std [16, 16]` | `1.171` ± `1.602` | `1.136` ± `0.1744` | `2.875` ± `1.016` | `37.95` ± `40.87` | `11.84` ± `10.72` | 1,938 | 14,592 | `2.926` | - | `5.5e+00` | `5.5e+00` | `5.5e+00` |
| `QNN-Std [16, 16] + aug x8 eq` | `1.088` ± `1.619` | `0.3884` ± `0.2401` | `0.9894` ± `0.3067` | `0.9648` ± `0.5907` | `0.6290` ± `0.3008` | 1,938 | 14,592 | `3.112` | - | `8.1e-01` | `8.1e-01` | `8.1e-01` |
| `DFF [width=] [64, 64]` | `1.256` ± `1.573` | `1.335` ± `0.1946` | `3.493` ± `1.770` | `22.16` ± `15.17` | `7.669` ± `3.998` | 6,930 | 13,714 | `5.733` | - | `9.0e+00` | - | - |
| `DFF [width=] [64, 64] + aug x8 eq` | `1.184` ± `1.594` | `0.4787` ± `0.2495` | `1.186` ± `0.4359` | `1.635` ± `1.058` | `0.8840` ± `0.4135` | 6,930 | 13,714 | `5.830` | - | `1.4e+00` | - | - |
| `DFF [width=] [64, 64] + aug x8` | `1.181` ± `1.598` | `0.4925` ± `0.2495` | `1.058` ± `0.3107` | `1.441` ± `0.9237` | `0.7641` ± `0.3106` | 6,930 | 13,714 | `42.56` | - | `2.0e+00` | - | - |

10 seeds, 960 train / 600 test rows; mean ± 95% CI (Student t). Split: by orbital plane: train and id within 25 deg of the z axis, ood tilted by 65..115 deg. Pareto marks arms not dominated in (train time, ood_rmse) and (forward FLOPs, ood_rmse).
<!-- END GENERATED: nbody_rollout -->

One-step error does not separate the equivariant arm (`0.3636` ± `0.2792`)
from the augmented baselines (`0.3884` ± `0.2401` for the best). The
intervals are wide because of the data, not the models: in the
in-distribution column the interval exceeds the mean for every arm, and in
the per-seed run files four of the ten data draws give one-step OOD errors
of roughly 0.6 to 1.0 for the equivariant and the augmented arms alike. Why
those draws are hard was not investigated. A comparison on this task needs a
paired design or a metric that is robust to such draws.

Over 40 steps the equivariant arm stays closer to the reference (`0.4955` ±
`0.1492` against `0.9894` ± `0.3067` for the best baseline). No arm conserves
energy or angular momentum: the drift columns are of order one for the
equivariant arm as well, and its advantage on them is within the intervals.
Equivariance constrains how the predicted step transforms, not what it
conserves.

### Crystal systems under O(3)

Three lattice vectors in random order, seven classes.

<!-- BEGIN GENERATED: crystal_system -->
| Model | near-conventional [%] | rotated [%] | rotated + inverted [%] | Params | FLOPs/sample | Train [s] | Pareto | Equiv. err fp32 | fp16 | bf16 | Parity err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-Cl(3,0) O(3)-equivariant [16, 16]` | `83.71` ± `2.472` | `84.43` ± `1.771` | `84.57` ± `2.278` | 1,221 | 7,624 | `3.041` | time, FLOPs | `1.2e-06` | `4.2e-03` | `3.8e-02` | `1.2e-06` |
| `QNN-SO3-Equiv [16, 16]` | `94.82` ± `2.012` | `94.82` ± `2.169` | `79.00` ± `1.702` | 1,973 | 8,811 | `3.695` | - | `1.3e-06` | `6.3e-03` | `4.1e-02` | `9.7e-01` |
| `QNN-Std [16, 16]` | `77.93` ± `2.885` | `26.04` ± `1.327` | `13.46` ± `1.336` | 1,991 | 15,104 | `3.699` | - | `1.0e+00` | `1.0e+00` | `1.0e+00` | `1.0e+00` |
| `QNN-Std [16, 16] + aug x8 eq` | `25.25` ± `2.247` | `16.68` ± `1.415` | `13.21` ± `1.647` | 1,991 | 15,104 | `3.767` | - | `1.5e-01` | `1.5e-01` | `1.5e-01` | `1.7e-01` |
| `DFF [width=] [64, 64]` | `81.79` ± `1.629` | `26.29` ± `1.304` | `15.11` ± `1.043` | 6,215 | 12,295 | `6.943` | - | `1.0e+00` | - | - | `1.0e+00` |
| `DFF [width=] [64, 64] + aug x8 eq` | `13.50` ± `0.9313` | `13.64` ± `1.419` | `14.71` ± `0.8061` | 6,215 | 12,295 | `7.041` | - | `1.1e-01` | - | - | `1.1e-01` |
| `DFF [width=] [64, 64] + aug x8` | `18.46` ± `3.322` | `15.07` ± `1.663` | `13.36` ± `1.193` | 6,215 | 12,295 | `49.47` | - | `1.5e-01` | - | - | `1.5e-01` |

10 seeds, 840 train / 840 test rows; mean ± 95% CI (Student t). Split: by orientation: train and id within 20 deg of the conventional setting; rot: random rotations; improper: random rotations combined with inversion. Pareto marks arms not dominated in (train time, improper_acc_pct) and (forward FLOPs, improper_acc_pct).
<!-- END GENERATED: crystal_system -->

The O(3)-equivariant Cl(3,0) arm gives the same accuracy on all three parts
(`83.71%`, `84.43%`, `84.57%`). The SO(3) arm is about ten points better
under proper rotations (`94.82%`) and five points worse once an inversion is
applied (`79.00%`), so exact parity invariance was bought with accuracy here.
The baselines classify the near-conventional setting (`77.93%`, `81.79%`)
and fall to `26%` under rotation and to chance (14.3%) under inversion.
Augmentation does not rescue them at this budget: all three augmented arms
end between `13.21%` and `25.25%` on every part, including the setting they
could classify before.

## 4. Compute studies

### Hamilton low-rank factorization

A standard quaternion teacher `4 -> 32 -> 32 -> 1` whose hidden transition
has Hamilton rank 4 generates the targets; students share the widths and
differ in `qnn.lowRank`. Two full-rank networks of smaller width are the
alternative way to spend fewer parameters.

<!-- BEGIN GENERATED: lowrank_teacher -->
| Model | test RMSE | test R^2 | train RMSE | Params | FLOPs/sample | Train [s] | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|
| `QNN-Std [32, 32] full rank` | `0.3045` ± `0.0127` | `0.9562` ± `0.0133` | `0.2111` ± `0.0095` | 4,996 | 38,400 | `5.291` | - |
| `QNN-Std [32, 32] rank 16` | `0.3114` ± `0.0152` | `0.9545` ± `0.0136` | `0.2333` ± `0.0086` | 4,996 | 38,400 | `5.645` | - |
| `QNN-Std [32, 32] rank 8` | `0.2690` ± `0.0245` | `0.9675` ± `0.0066` | `0.2101` ± `0.0192` | 2,948 | 22,016 | `4.181` | - |
| `QNN-Std [32, 32] rank 4 (teacher rank)` | `0.2270` ± `0.0276` | `0.9770` ± `0.0045` | `0.1837` ± `0.0202` | 1,924 | 13,824 | `3.353` | time, FLOPs |
| `QNN-Std [32, 32] rank 2` | `0.4685` ± `0.0150` | `0.8961` ± `0.0316` | `0.4197` ± `0.0139` | 1,188 | 7,936 | `2.822` | - |
| `QNN-Std [19, 19] full rank (parameters of rank 4)` | `0.3044` ± `0.0117` | `0.9559` ± `0.0140` | `0.2380` ± `0.0089` | 1,980 | 14,896 | `2.662` | time |
| `QNN-Std [12, 12] full rank (half the parameters of rank 4)` | `0.3352` ± `0.0125` | `0.9460` ± `0.0178` | `0.2932` ± `0.0106` | 916 | 6,720 | `1.555` | time, FLOPs |

10 seeds, 2048 train / 512 test rows; mean ± 95% CI (Student t). Split: independent uniform draws; targets from a fixed-seed teacher with a rank-4 hidden transition. Pareto marks arms not dominated in (train time, rmse) and (forward FLOPs, rmse).
<!-- END GENERATED: lowrank_teacher -->

When the target has low rank, matching it is better than full rank and
better than narrowing: the rank-4 student (`0.2270`, 1,924 parameters) is
ahead of the full-rank student (`0.3045`, 4,996) and of the `[19, 19]`
network with the same parameter count (`0.3044`, 1,980). Rank 8 is in
between, rank 16 has as many parameters as full rank and performs like it,
and rank 2, below the teacher's rank, is the worst arm (`0.4685`).

This is the best case for the option. The teacher was built to have exactly
the structure that `lowRank` assumes. An earlier single-seed pilot on a
rotor-composition task, which is not part of the snapshot, showed no benefit
from reduced rank, and that task was replaced by this one. Nothing here
shows that low rank helps on a task that was not constructed for it.

### CUDA batch path

The same recipe (batch 256, four epochs) on the per-sample CPU path and on
the batched CUDA path (`qnn.device = DEVICE_CUDA`), measured with one worker
at a time on an RTX 4080 SUPER and a 12-core Ryzen 9 3900X, with a load
average between 2 and 5 from unrelated processes.

<!-- BEGIN GENERATED: scale_rotor_chain -->
| Model | Device | Params | First run [ms] | Later runs [ms] | Speedup vs CPU, first run | Speedup vs CPU, later runs | Test error [deg] |
|---|---|---:|---:|---:|---:|---:|---:|
| `QNN-Std [32, 32]` | CPU | 6,532 | `84.33` | `84.44` (`84.19` to `84.88`) | - | - | `63.60` ± `4.339` |
| `QNN-Std [32, 32]` | CUDA | 6,532 | `196.0` | `9.262` (`9.084` to `9.686`) | `0.4x` | `9.1x` | `63.60` ± `4.339` |
| `QNN-SO3-Equiv [32, 32]` | CPU | 6,467 | `67.50` | `67.77` (`67.51` to `67.93`) | - | - | `21.51` ± `1.694` |
| `QNN-SO3-Equiv [32, 32]` | CUDA | 6,467 | `176.3` | `9.784` (`9.713` to `9.884`) | `0.4x` | `6.9x` | `21.51` ± `1.694` |
| `QNN-Std [128, 128]` | CPU | 75,268 | `795.1` | `791.9` (`789.1` to `794.9`) | - | - | `101.5` ± `9.353` |
| `QNN-Std [128, 128]` | CUDA | 75,268 | `214.5` | `19.24` (`19.01` to `19.44`) | `3.7x` | `41.2x` | `101.5` ± `9.353` |
| `QNN-SO3-Equiv [128, 128]` | CPU | 75,011 | `533.1` | `512.9` (`504.6` to `520.6`) | - | - | `20.27` ± `1.668` |
| `QNN-SO3-Equiv [128, 128]` | CUDA | 75,011 | `225.5` | `20.22` (`19.95` to `20.55`) | `2.4x` | `25.4x` | `20.27` ± `1.668` |
| `QNN-Std [512, 512]` | CPU | 1,087,492 | `10819` | `10709` (`10641` to `10817`) | - | - | `142.4` ± `7.908` |
| `QNN-Std [512, 512]` | CUDA | 1,087,492 | `498.8` | `172.1` (`168.1` to `176.4`) | `21.7x` | `62.2x` | `142.4` ± `7.908` |
| `QNN-SO3-Equiv [512, 512]` | CPU | 1,086,467 | `6739` | `6546` (`6488` to `6661`) | - | - | `19.57` ± `0.7181` |
| `QNN-SO3-Equiv [512, 512]` | CUDA | 1,086,467 | `519.5` | `178.1` (`175.0` to `185.2`) | `13.0x` | `36.8x` | `19.57` ± `0.7181` |

5 runs per arm, one worker at a time. All runs of an arm share one process. `First run` is the first training run of that process (seed 1000) and is what a program that trains a single model gets; `Later runs` is the mean (minimum to maximum) of the other 4 runs. The two are not averaged because they differ systematically on the CUDA path (see the text). Each run is 4 epochs over 1024 rows at batch 256, i.e. 16 optimizer steps: a throughput measurement. The networks are far from converged, and the error column (mean ± 95% CI over all runs) only shows that both devices train the same model.
<!-- END GENERATED: scale_rotor_chain -->

Both devices train the same model: the error columns agree to the printed
digits. How much faster the device is depends on the width and on whether
the process has trained before. At width 32 a single short run is slower on
the device (`0.4x`); at width 512 it is `21.7x` and `13.0x` faster. Later
runs in the same process are `6.9x` to `62.2x` faster than the CPU.

The gap between the first and later runs has two parts. One is a fixed
start-up of about 0.2 s. The other grows with the number of steps and with
the parameter count, and was traced with `perf` at width 512: the whole
excess sits in the host-side optimizer update, which runs about 2.5 times
slower in the first training run of a process, and it disappears when the
glibc allocator is kept from changing where it places large arrays
(`MALLOC_MMAP_THRESHOLD_`, `MALLOC_TRIM_THRESHOLD_`). The device kernels are
not involved. The mechanism behind the slower update was not established,
and the profile is a one-off measurement outside the snapshot. Two
consequences are certain: a program that trains one model gets the
first-run figure, and even without that slowdown the host optimizer takes
about half of the training time at width 512 (49% to 58% of the samples of a
profile with the allocator settings above, depending on whether kernel time
is counted as training), which bounds what the device path can gain while
the optimizer stays on the host.

The same widths trained for 200 epochs on the device path:

<!-- BEGIN GENERATED: wide_rotor_chain -->
| Model | Test error [deg] | Train RMSE | Params | First run [s] | Later runs [s] | Equiv. err fp32 | fp16 | bf16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `QNN-Std [32, 32] CUDA` | `20.07` ± `1.155` | `0.1083` ± `0.0048` | 6,532 | `0.6215` | `0.4465` (`0.4451` to `0.4491`) | `9.8e-02` | `9.7e-02` | `9.9e-02` |
| `QNN-SO3-Equiv [32, 32] CUDA` | `1.799` ± `0.1974` | `0.0087` ± `0.0011` | 6,467 | `0.6398` | `0.4745` (`0.4736` to `0.4757`) | `3.8e-07` | `4.9e-04` | `3.8e-03` |
| `QNN-Std [128, 128] CUDA` | `20.26` ± `0.8669` | `0.1140` ± `0.0038` | 75,268 | `1.527` | `0.9394` (`0.9374` to `0.9427`) | `9.9e-02` | `9.8e-02` | `9.7e-02` |
| `QNN-SO3-Equiv [128, 128] CUDA` | `2.040` ± `0.2202` | `0.0101` ± `7.3e-04` | 75,011 | `1.564` | `0.9864` (`0.9854` to `0.9874`) | `4.8e-07` | `4.7e-04` | `4.0e-03` |
| `QNN-Std [512, 512] CUDA` | `27.76` ± `8.510` | `0.1445` ± `0.0396` | 1,087,492 | `15.26` | `8.290` (`8.238` to `8.360`) | `2.3e-01` | `2.3e-01` | `2.4e-01` |
| `QNN-SO3-Equiv [512, 512] CUDA` | `2.715` ± `0.1364` | `0.0146` ± `2.4e-04` | 1,086,467 | `15.37` | `8.553` (`8.509` to `8.607`) | `7.3e-07` | `4.9e-04` | `4.0e-03` |

5 seeds, 1024 train / 256 test rows, 200 epochs at batch 256; mean ± 95% CI (Student t). All runs of an arm share one process. `First run` is the first training run of that process (seed 1000) and is what a program that trains a single model gets; `Later runs` is the mean (minimum to maximum) of the other 4 runs. The two are not averaged because they differ systematically on the CUDA path (see the text).
<!-- END GENERATED: wide_rotor_chain -->

The device path makes a network with a million parameters trainable in 8 to
15 s, and it trains: the equivariant arm reaches `2.715` degrees at width 512.
It does not show that wider is better. On this task the equivariant arm is
best at width 32 (`1.799` degrees) and the standard arm does not improve
with width either (`20.07`, `20.26`, `27.76` degrees). The learning rate was
scaled down with width by a fixed rule and not tuned per width, so this is
not evidence against width in general; it is the absence of evidence for it.

### Cost of the modular engine on existing configurations

The program rebuilt `sgd_qnn.cpp` around composable operations. With every
new option off, the engine reproduces the previous benchmark metrics exactly
(180 records of `scripts/benchqnnvsdff.sh --tasks all`, no differences),
provided both are compiled with `-ffp-contract=off`, which the QNN engine now
uses. It also runs at the previous speed:

| Records | Count | Training time, min / median / max | Prediction time, min / median / max |
|---|---:|---|---|
| `TYPE_QNN`: XOR and parity | 16 | `-6.4%` / `-2.8%` / `+1.7%` | `-9.9%` / `-4.8%` / `-0.3%` |
| `TYPE_QNN`: Iris and Wine | 15 | `-5.8%` / `-2.9%` / `-0.6%` | `-7.0%` / `-4.7%` / `-1.0%` |
| `TYPE_QNN`: Dow Jones OHLC | 6 | `-5.1%` / `-3.3%` / `-1.3%` | `-11.2%` / `-10.0%` / `-8.0%` |
| `TYPE_QNN`: Tier 1 | 40 | `-3.0%` / `+0.1%` / `+3.2%` | `-5.9%` / `-2.0%` / `+2.8%` |
| `TYPE_QNN`: Tier 2 | 40 | `-5.0%` / `-1.5%` / `+1.3%` | `-7.7%` / `-3.7%` / `+4.4%` |
| `TYPE_QNN`: all records | 117 | `-6.4%` / `-1.6%` / `+3.2%` | `-11.2%` / `-3.4%` / `+4.4%` |
| `TYPE_DFF`: all records (control) | 63 | `-2.9%` / `+1.0%` / `+6.6%` | `-4.4%` / `+1.0%` / `+4.4%` |

Current engine against the previous one (`pants@5f8756927` built with the
same flag): training time (`train_ms_mean`) and prediction time
(`predict_sample_us`) of every record, as candidate / baseline - 1. Both
sides are CUDA-enabled builds; the full suite ran three times per engine,
interleaved, one process at a time, and each record is timed by the median of
its three runs. The table is the output of
[`scripts/benchqnnvsdff/compare_timing.py`](../scripts/benchqnnvsdff/compare_timing.py)
for those six runs, which are not part of the checked snapshot.

- **Control.** The `TYPE_DFF` records execute none of the changed code. Their
  range is the noise of a single record under this protocol and their median
  the drift between the two sides.
- **Slower records.** 17 of the 117 `TYPE_QNN` records train more than 1%
  slower than before and one more than 3% (`+3.2%`). Of the 63 control
  records, 33 and 8 do.
- **By task and configuration.** No task has a `TYPE_QNN` median above
  `+0.7%` in training, and none is more than 0.1 points above the median of
  its own control records. Grouped by layer mode, activation and optimizer,
  the medians are between `-2.6%` and `+0.6%` in training and between `-5.8%`
  and `-1.8%` in prediction.
- **Instructions.** On ten sampled configurations the current engine executes
  3.2% to 6.0% fewer user-mode instructions per benchmark process than the
  previous one. Unlike the timings, this does not depend on the machine's
  load or on where the code is placed.

The first modular version of the engine was slower. Built like the baseline,
it trained 5.6% to 15.5% slower and predicted 6.3% to 22.8% slower on those
ten configurations, with 5.5% to 11.3% more instructions. Two changes removed
that, neither of which alters a result:

1. **One source, two row functions.** The function that runs a row is
   compiled twice: once with every optional feature (tokens, paired nodes,
   species table, low rank, residual, attention, normalization, precision
   probe) pinned off at compile time, for plain dense networks, and once in
   general form. With a per-row layout check that no longer allocates, this
   brought the instruction count to between 1.0% below and 2.5% above the
   previous engine and the training time to between 1.0% and 6.0% above it.
   A unit test trains twins on both functions and requires identical bits.
2. **No allocation per row.** Dropout masks, the backpropagated gradient and
   the softmax buffers are kept in the network state instead of being
   allocated for every row, which the previous engine also did. This is what
   takes the instruction count below the previous engine's.

Inlining the transition kernels into the row function again was the first
explanation considered for the slowdown. It was measured and rejected: it
gave no consistent gain on the networks of this benchmark and made SO(3)
layers of width 128 and 512 train 8% and 16% slower on the CPU. Why the
kernels compile to slower code inside the row function was not investigated.
The kernels are left to the compiler's inlining heuristics.

Limits of this comparison:

- **Scope.** Only configurations that existed before the program have a
  baseline from the previous engine. Networks that use the new options run
  the general row function, which shares the second change but was not
  otherwise tuned. Against the engine from before the two changes, eleven
  such arms (paired, token, attention, low-rank, residual and normalized
  networks) train -2.6% to +3.2% differently, measured one process at a
  time with six timed runs per side; three `TYPE_DFF` control arms range
  from -2.6% to +1.1% under the same protocol. The general function was
  therefore neither sped up nor slowed down measurably.
- **Prediction time.** In that same measurement the control arms predict
  1.4% to 4.6% faster on the current build although their code is unchanged,
  so a difference of that size between two builds is not evidence about the
  engine. The prediction column of the table above shows that prediction is
  not slower than before; it does not establish that it is faster.
- **Width.** The benchmark's networks are at most eight quaternions wide. The
  width study above has no baseline from the previous engine. Against its own
  run from before the two changes, taken a few hours earlier on the same
  machine, the CPU arms with standard layers train 8% to 14% faster and
  those with SO(3) layers within 3%.
- **Build configuration.** The same source trains measurably differently in
  different builds: the previous engine was 0.5% to 9% slower in a CPU-only
  build than in a CUDA-enabled one on five sampled configurations. Both sides
  of a comparison have to be built alike, and differences of a few percent
  are at the edge of what this protocol resolves.
- **Memory.** The current engine uses more heap than the previous one. The
  benchmark's `Peak Heap Delta` is higher for all 117 `TYPE_QNN` records, by
  0.4 to 3.8 KiB; the largest increase is an Iris network at 27.2 KiB
  against 23.4 KiB. That counter includes freed chunks in glibc's thread
  cache, which depend on the allocation pattern. With the cache disabled the
  same network peaks at 17.8 KiB against 16.9 KiB, so about 1 KiB is live
  memory: the modular state has more arrays, and the second change keeps
  buffers that used to be freed after every row. The `TYPE_DFF` records
  moved by less than 0.5 KiB.

## Deviations from the plan

The program plan is
[`docs/superpowers/plans/2026-11-27-qnn-evaluation-program.md`](superpowers/plans/2026-11-27-qnn-evaluation-program.md).
The runs differ from it in these points.

| Plan item | Planned | Run | Consequence |
|---|---|---|---|
| D2.1 inertial attitude | EuRoC MAV IMU + ground-truth attitude | BROAD (Laidig et al., 2021): gyroscope + optical ground truth, five undisturbed recordings | Only the undisturbed slow- and fast-rotation recordings and only the gyroscope channel are used; no flight dynamics. The EuRoC host did not answer a request from the build machine on 2026-11-27 (connection timeout). |
| D1.2 QM9 targets | gap, U0, dipole from the `dsgdb9nsd` xyz files | `gdb9.sdf` from the DeepChem mirror: dipole magnitude, gap, U0 atomization energy per atom | No partial charges in this file, so the dipole is a scalar magnitude and QM9 carries no equivariant vector target here. 7,500 of 133,885 molecules: 6,000 of the 22,291 with at most 8 heavy atoms and 1,500 of the 111,594 with 9. |
| D1.3 chirality | QM9 stereocentres + exact mirror images | as planned; the substituent ranking is an in-house sphere-wise approximation of CIP | Labels are consistent handedness values, not validated R/S descriptors (section 2). 6,000 of 217,753 centres. |
| D2.5 crystallography | point-group symmetry targets from synthetic point-group orbits | the seven crystal systems, classified from three lattice vectors | Covers the lattice holohedries only, not the 32 crystallographic point groups. |
| A2.1 low rank | Hamilton low-rank factorization | evaluated on a teacher constructed with rank 4 | Best case only (section 4). |
| A2.3 CUDA | CUDA QNN kernels | batched path for dense standard and SO(3) networks with split or polar tanh | Token, attention, paired (dual / Cl(3,0)), low-rank and normalized networks run on the CPU path only; the device path rejects them. The optimizer stays on the host. |
| P5 wall-clock | wall-clock training time | measured while the driver keeps half the cores busy with other pairs | `Train [s]` is not an isolated timing and separates only arms whose training times differ by more than about a factor of 1.5 (see "Reading the tables"). The CUDA study is the exception and runs one worker at a time. |

Subset sizes (4,000 MD17 frames per molecule, 800 + 200 ModelNet10 shapes at
32 points, 1,200 BROAD windows per recording) were chosen so that the
per-sample CPU trainer finishes ten seeds of every arm; they are far below
the sizes used in the literature for these datasets.
