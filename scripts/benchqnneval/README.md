# QNN Evaluation Program Harness

`scripts/benchqnneval.sh` runs the evaluation program that follows
[`docs/qnn-vs-dff.md`](../../docs/qnn-vs-dff.md): the rotation-augmentation
ablation, real quantum-chemistry tasks, new modalities, and the compute
studies. Results and analysis: [`docs/qnn-eval-program.md`](../../docs/qnn-eval-program.md).

The baseline / Tier 1 / Tier 2 tables keep their own harness
([`scripts/benchqnnvsdff/`](../benchqnnvsdff/README.md)).

## Layout

- `scripts/benchqnneval.sh`: driver. Builds the worker, runs one isolated
  process per `(task, arm)` pair in parallel and writes `results.json`
  (JSON Lines, one object per pair).
- `bench_qnn_eval.cpp`: worker. One `(task, arm)` pair over N seeds.
- `eval_common.h`: task description (symmetry of the inputs, layout of the
  outputs), group actions, rotation augmentation, layout-aware metrics, the
  symmetry probe, per-feature input standardization, seed statistics.
- `eval_model.h`: model arms, network construction, analytical parameter and
  forward-FLOP accounting.
- `tasks_augment.cpp`, `tasks_external.cpp`, `tasks_synthetic.cpp`: task
  builders and arm tables.
- `fetch_datasets.sh`, `prep_datasets.py`: external data (pinned SHA-256
  digests, standard-library Python only).
- `render_tables.py`: renders the documentation tables from the JSON.

## Running

```sh
bash scripts/benchqnneval/fetch_datasets.sh          # once; ~1.4 GB raw, ~20 MB prepared
bash scripts/benchqnneval.sh --list
bash scripts/benchqnneval.sh --tasks augment          # rotation-augmentation ablation
bash scripts/benchqnneval.sh --tasks tier3,tier4      # real data + new modalities
bash scripts/benchqnneval.sh --tasks lowrank_teacher
bash scripts/benchqnneval.sh --tasks scale_rotor_chain,wide_rotor_chain --seeds 5 --jobs 1
```

`--tasks` accepts task names and the groups `augment`, `tier3`, `tier4`,
`scaling`, `all`. `--epoch-scale 0.05 --seeds 1` is a smoke test. The worker's
`--override` flag replaces arm fields for hyper-parameter pilots; published
numbers always come from the arm tables.

## Tasks

| Group | Task | Data | Split (train -> test parts) |
|---|---|---|---|
| `augment` | `aug_so3_rot_ood`, `aug_so3_comp_ood`, `aug_mol_pes_ood`, `aug_kepler_ood`, `aug_slater_ood`, `aug_chiral_ood` | Tier 1 / Tier 2 library loaders | the documented OOD protocols |
| `tier3` | `md17_{ethanol,malonaldehyde,uracil,aspirin}` | MD17 DFT energies + forces | relaxed 60% of frames by potential energy -> `id`, most strained 20% -> `ood` |
| `tier3` | `qm9_props` | QM9 dipole, HOMO-LUMO gap, atomization energy | <= 8 heavy atoms -> `id`, 9 heavy atoms -> `ood` |
| `tier3` | `qm9_chirality` | QM9 tetrahedral carbon stereocentres | orientation cone -> `id`, `mirror` (enantiomers of training centres), `rot` (any orientation) |
| `tier4` | `imu_broad` | BROAD gyroscope + optical ground truth | slow rotation -> `id` (other recording), `ood` (fast rotation) |
| `tier4` | `modelnet10` | ModelNet10, 32 surface points | canonical pose -> `aligned`, `rotated` |
| `tier4` | `se3_line_transform`, `se3_pose_compose` | synthetic rigid motions | near the base frame -> `id`, displaced frames -> `ood` |
| `tier4` | `franka_fk`, `franka_diff_ik` | Franka Panda kinematics | near the base frame -> `id`, displaced frames -> `ood` |
| `tier4` | `nbody_rollout` | three-body gravity, RK4 reference | orbital plane within 25 deg of z -> `id`, 65..115 deg -> `ood`; 40-step rollout |
| `tier4` | `crystal_system` | seven crystal systems from lattice vectors | conventional setting -> `id`, `rot`, `improper` |
| `scaling` | `scale_rotor_chain` | 16-rotor products | CPU vs CUDA at widths 32 / 128 / 512, four epochs (throughput) |
| `scaling` | `wide_rotor_chain` | 16-rotor products | the same widths on CUDA for 200 epochs |
| `scaling` | `lowrank_teacher` | rank-4 quaternion teacher | Hamilton low-rank factorization vs full rank and vs narrower full-rank networks |

## Protocol

- **Seeds.** 10 seeds per pair by default, numbered 1000..1009 (data draw /
  subset and model initialization both follow the seed). Tables report the
  mean and the half-width of the two-sided 95% Student-t interval.
- **No validation split.** Arms train for a fixed number of epochs. The arm
  tables were tuned with `--seeds 1 --override ...` pilots scored on the test
  parts, so seed 1000 and the reported test parts were seen during tuning.
  A study that needs unbiased close comparisons has to add a validation part
  to the task builders and retune on it.
- **Splits by geometry.** Every OOD part is defined by a physical or
  geometric criterion (strain energy, molecular size, orientation, motion,
  reference frame, orbital plane), never by row index.
- **Rotation augmentation.** `+ aug xK` trains on K randomly transformed
  copies of the training set (rotations; rigid motions for the SE(3) tasks)
  with the same epochs, i.e. K times more gradient steps. `+ aug xK eq`
  divides the epochs by K so the number of gradient steps matches the
  unaugmented arm.
- **Baseline preprocessing.** Non-equivariant arms (DFF, QNN-Std) on the
  `tier3` / `tier4` tasks get per-feature z-scored inputs fitted on their
  training rows; equivariant arms only use isotropic scales. The `augment`
  group keeps the preprocessing of the documented Tier 1 / Tier 2 runs.
- **Symmetry probe.** `equiv_err` is `max |f(g x) - g f(x)|` over sampled test
  rows and random group elements, in fp32 and, for QNN arms, with weights and
  every layer's values rounded to fp16 / bf16 (`qnn.evalPrecision`). Tasks
  with O(3) structure also report the error under improper elements.
- **Compute.** `params_active` counts scalars that receive a gradient;
  `flops_forward` counts multiplies and adds of one forward pass
  (`eval_model.h`); `train_ms` is wall-clock per seed with the driver's
  default of half the cores busy. The Pareto column marks arms that no other
  arm beats on both cost and the task's primary metric.
- **CUDA timings.** The two rotor-chain tasks run with `--jobs 1`. All seeds
  of an arm share one process, and on the CUDA path the first training run of
  a process is systematically slower than the later ones, so their tables
  list `First run` (seed 1000) and `Later runs` separately instead of a mean.
  The snapshot keeps the per-seed `train_ms` values for this purpose.
- **Summary table.** The `summary` block compares the best equivariant arm
  trained without augmentation with the best baseline of each kind, where
  non-learned references count as baselines. Cells are selected on the
  reported metric; the caption says so.

## Snapshot and documentation check

The committed snapshot is the concatenation of four runs: `augment`,
`tier3,tier4`, `lowrank_teacher` (10 seeds each, default `--jobs`) and
`scale_rotor_chain,wide_rotor_chain` (`--seeds 5 --jobs 1`).

```sh
cat OUT_A/results.json OUT_B/results.json > all.json
python3 scripts/benchqnneval/render_tables.py --json all.json --compact unit-tests/data/qnn_eval_benchmark.json
python3 scripts/benchqnneval/render_tables.py --json unit-tests/data/qnn_eval_benchmark.json --doc docs/qnn-eval-program.md --write
bash unit-tests/checkdocsqnneval.sh
```

`unit-tests/test.sh` runs the check with the default suite, `nnall` and `qnn`,
and as `bash unit-tests/test.sh docs-qnneval`.
