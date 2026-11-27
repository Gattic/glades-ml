#!/usr/bin/env python3
"""Render the QNN evaluation-program tables from benchmark JSON.

The documentation tables are generated, never typed: every block between

    <!-- BEGIN GENERATED: <task> -->
    <!-- END GENERATED: <task> -->

markers in the document is replaced by the table rendered from the JSON
Lines file written by scripts/benchqnneval.sh.

Usage:
  render_tables.py --json RESULTS --doc DOC --write   rewrite the blocks
  render_tables.py --json RESULTS --doc DOC --check   exit 1 if any block differs
  render_tables.py --json RESULTS --compact OUT       snapshot: keep summaries, drop per-seed
                                                      values except the training times
  render_tables.py --json RESULTS --task NAME         print one table

Standard library only.
"""
import argparse
import json
import re
import sys

# Metric columns per task: (metric key, column title).
COLUMNS = {
    "aug_chiral_ood": [("acc_pct", "OOD accuracy [%]"), ("ce", "OOD cross-entropy")],
    "md17": [("id_scalar_mae", "E MAE id [kcal/mol]"), ("id_vec_mae", "F MAE id [kcal/mol/A]"),
             ("ood_scalar_mae", "E MAE ood [kcal/mol]"), ("ood_vec_mae", "F MAE ood [kcal/mol/A]"),
             ("ood_vec_angle_deg", "F angle ood [deg]")],
    "qm9_props": [("id_mu_mae", "mu MAE id [D]"), ("id_gap_mae", "gap MAE id [eV]"),
                  ("id_u0_mae", "U0 MAE id [kcal/mol/atom]"), ("ood_mu_mae", "mu MAE ood [D]"),
                  ("ood_gap_mae", "gap MAE ood [eV]"), ("ood_u0_mae", "U0 MAE ood [kcal/mol/atom]")],
    "qm9_chirality": [("id_sign_acc_pct", "held-out [%]"), ("mirror_sign_acc_pct", "enantiomers of train [%]"),
                      ("rot_sign_acc_pct", "held-out, rotated [%]")],
    "imu_broad": [("id_rot_angle_deg", "error id [deg]"), ("ood_rot_angle_deg", "error ood [deg]")],
    "modelnet10": [("aligned_acc_pct", "aligned accuracy [%]"), ("rotated_acc_pct", "rotated accuracy [%]")],
    "se3": [("id_rmse", "RMSE id"), ("ood_rmse", "RMSE ood"), ("ood_vec_angle_deg", "vector angle ood [deg]")],
    "franka_fk": [("id_rot_err_deg", "rotation id [deg]"), ("id_trans_err_mm", "translation id [mm]"),
                  ("ood_rot_err_deg", "rotation ood [deg]"), ("ood_trans_err_mm", "translation ood [mm]")],
    "franka_diff_ik": [("id_scalar_mae", "joint-rate MAE id"), ("ood_scalar_mae", "joint-rate MAE ood"),
                       ("ood_r2", "R^2 ood")],
    "nbody_rollout": [("id_rmse", "1-step RMSE id"), ("ood_rmse", "1-step RMSE ood"),
                      ("rollout_pos_err", "40-step position error"), ("rollout_energy_drift", "energy drift"),
                      ("rollout_angmom_drift", "angular-momentum drift")],
    "crystal_system": [("id_acc_pct", "near-conventional [%]"), ("rot_acc_pct", "rotated [%]"),
                       ("improper_acc_pct", "rotated + inverted [%]")],
    "rotor_chain": [("rot_angle_deg", "test error [deg]"), ("train_rmse", "train RMSE")],
    "lowrank_teacher": [("rmse", "test RMSE"), ("r2", "test R^2"), ("train_rmse", "train RMSE")],
    "default": [("rmse", "OOD RMSE"), ("vec_angle_deg", "vector angle [deg]"), ("r2", "R^2")],
}

# Non-learned reference rows: (metric key, row label).
REFERENCES = {
    "imu_broad": [(("id_gyro_integration_deg", "ood_gyro_integration_deg"), "Plain gyro integration (not learned)")],
}


def load(path):
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("{"):
                records.append(json.loads(line))
    return records


def columns_for(task):
    for prefix in ("aug_chiral_ood", "md17", "qm9_props", "qm9_chirality", "imu_broad", "modelnet10", "se3",
                   "franka_fk", "franka_diff_ik", "nbody_rollout", "crystal_system", "lowrank_teacher"):
        if task.startswith(prefix):
            return COLUMNS[prefix]
    if task.endswith("rotor_chain"):
        return COLUMNS["rotor_chain"]
    return COLUMNS["default"]


def fmt(value):
    a = abs(value)
    if a == 0.0:
        return "0"
    if a >= 1000.0:
        return "%.0f" % value
    if a >= 100.0:
        return "%.1f" % value
    if a >= 10.0:
        return "%.2f" % value
    if a >= 1.0:
        return "%.3f" % value
    if a >= 1e-3:
        return "%.4f" % value
    return "%.1e" % value


def cell(summary):
    if summary is None:
        return "-"
    if summary["n"] > 1:
        return "`%s` ± `%s`" % (fmt(summary["mean"]), fmt(summary["ci95"]))
    return "`%s`" % fmt(summary["mean"])


def count(value):
    return "{:,}".format(int(round(value)))


def pareto_front(points, lower_is_better):
    """Indices of points not dominated in (cost, quality)."""
    front = set()
    for i, (cost_i, q_i) in enumerate(points):
        dominated = False
        for j, (cost_j, q_j) in enumerate(points):
            if i == j:
                continue
            better_q = (q_j <= q_i) if lower_is_better else (q_j >= q_i)
            strictly = (cost_j < cost_i) or ((q_j < q_i) if lower_is_better else (q_j > q_i))
            if cost_j <= cost_i and better_q and strictly:
                dominated = True
                break
        if not dominated:
            front.add(i)
    return front


def render_task(records):
    first = records[0]
    task = first["task"]
    cols = columns_for(task)
    primary = first["primary"]
    lower = first["lower_is_better"]
    has_symmetry = any(r["symmetry"] for r in records)
    has_parity = any("parity_err_fp32" in r["symmetry"] for r in records)

    quality = [r["metrics"][primary]["mean"] for r in records]
    by_time = pareto_front([(r["cost"]["train_ms"]["mean"], q) for r, q in zip(records, quality)], lower)
    by_flops = pareto_front([(r["flops_forward"], q) for r, q in zip(records, quality)], lower)

    header = ["Model"] + [title for _, title in cols] + ["Params", "FLOPs/sample", "Train [s]", "Pareto"]
    if has_symmetry:
        header += ["Equiv. err fp32", "fp16", "bf16"]
    if has_parity:
        header += ["Parity err"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]

    for i, r in enumerate(records):
        marks = []
        if i in by_time:
            marks.append("time")
        if i in by_flops:
            marks.append("FLOPs")
        row = ["`%s`" % r["label"]]
        row += [cell(r["metrics"].get(key)) for key, _ in cols]
        row += [count(r["params_active"]), count(r["flops_forward"]),
                "`%s`" % fmt(r["cost"]["train_ms"]["mean"] / 1000.0), ", ".join(marks) if marks else "-"]
        if has_symmetry:
            for key in ("equiv_err_fp32", "equiv_err_fp16", "equiv_err_bf16"):
                s = r["symmetry"].get(key)
                row.append("`%.1e`" % s["mean"] if s else "-")
        if has_parity:
            s = r["symmetry"].get("parity_err_fp32")
            row.append("`%.1e`" % s["mean"] if s else "-")
        lines.append("| " + " | ".join(row) + " |")

    for keys, label in REFERENCES.get(task, []):
        values = []
        for key in keys:
            s = first["metrics"].get(key)
            values.append("`%s`" % fmt(s["mean"]) if s else "-")
        pad = ["-"] * (len(header) - 1 - len(values))
        lines.append("| " + " | ".join([label] + values + pad) + " |")

    caption = "%d seeds, %d train / %d test rows; mean ± 95%% CI (Student t). Split: %s. " \
              "Pareto marks arms not dominated in (train time, %s) and (forward FLOPs, %s)." % (
                  first["seeds"], first["n_train"], first["n_test"], first["split"], primary, primary)
    failed = [(r["label"], r["failed_seeds"]) for r in records if r["failed_seeds"]]
    if failed:
        caption += " Diverged seeds excluded: " + ", ".join("%s (%d)" % f for f in failed) + "."
    return "\n".join(lines) + "\n\n" + caption


def run_times(record):
    """(first run, later runs) of one process, in milliseconds."""
    values = record["cost"]["train_ms"].get("values")
    if not values or len(values) < 2:
        raise ValueError("%s/%s: this table needs per-seed train_ms of at least two seeds"
                         % (record["task"], record["arm"]))
    return values[0], values[1:]


RUN_TIME_NOTE = ("All runs of an arm share one process. `First run` is the first training run of that process "
                 "(seed 1000) and is what a program that trains a single model gets; `Later runs` is the mean "
                 "(minimum to maximum) of the other %d runs. The two are not averaged because they differ "
                 "systematically on the CUDA path (see the text).")


def render_scaling(records):
    """CPU vs CUDA throughput at equal recipe."""
    first = records[0]
    primary = first["primary"]
    rows, cpu = [], {}
    for r in records:
        model, device = r["label"].rsplit(" ", 1)
        first_ms, later = run_times(r)
        later_mean = sum(later) / len(later)
        rows.append((r, model, device, first_ms, later, later_mean))
        if device == "CPU":
            cpu[model] = (first_ms, later_mean)

    lines = ["| Model | Device | Params | First run [ms] | Later runs [ms] | Speedup vs CPU, first run | "
             "Speedup vs CPU, later runs | Test error [deg] |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r, model, device, first_ms, later, later_mean in rows:
        speed_first = speed_later = "-"
        if device != "CPU" and model in cpu:
            speed_first = "`%.1fx`" % (cpu[model][0] / first_ms)
            speed_later = "`%.1fx`" % (cpu[model][1] / later_mean)
        lines.append("| `%s` | %s | %s | `%s` | `%s` (`%s` to `%s`) | %s | %s | %s |" % (
            model, device, count(r["params_active"]), fmt(first_ms), fmt(later_mean), fmt(min(later)),
            fmt(max(later)), speed_first, speed_later, cell(r["metrics"][primary])))

    steps = first["epochs"] * (-(-first["n_train"] // first["batch"]))
    caption = ("%d runs per arm, one worker at a time. " % first["seeds"] + RUN_TIME_NOTE % (first["seeds"] - 1) +
               " Each run is %d epochs over %d rows at batch %d, i.e. %d optimizer steps: a throughput "
               "measurement. The networks are far from converged, and the error column (mean ± 95%% CI over all "
               "runs) only shows that both devices train the same model." % (
                   first["epochs"], first["n_train"], first["batch"], steps))
    return "\n".join(lines) + "\n\n" + caption


def render_wide(records):
    """Device-path arms trained to a useful error, with run times split like render_scaling."""
    first = records[0]
    primary = first["primary"]
    lines = ["| Model | Test error [deg] | Train RMSE | Params | First run [s] | Later runs [s] | "
             "Equiv. err fp32 | fp16 | bf16 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        first_ms, later = run_times(r)
        row = ["`%s`" % r["label"], cell(r["metrics"][primary]), cell(r["metrics"].get("train_rmse")),
               count(r["params_active"]), "`%s`" % fmt(first_ms / 1000.0),
               "`%s` (`%s` to `%s`)" % (fmt(sum(later) / len(later) / 1000.0), fmt(min(later) / 1000.0),
                                        fmt(max(later) / 1000.0))]
        for key in ("equiv_err_fp32", "equiv_err_fp16", "equiv_err_bf16"):
            summary = r["symmetry"].get(key)
            row.append("`%.1e`" % summary["mean"] if summary else "-")
        lines.append("| " + " | ".join(row) + " |")
    caption = ("%d seeds, %d train / %d test rows, %d epochs at batch %d; mean ± 95%% CI (Student t). " % (
        first["seeds"], first["n_train"], first["n_test"], first["epochs"], first["batch"]) +
               RUN_TIME_NOTE % (first["seeds"] - 1))
    return "\n".join(lines) + "\n\n" + caption


def render_block(task, tasks):
    if task == "scale_rotor_chain":
        return render_scaling(tasks[task])
    if task == "wide_rotor_chain":
        return render_wide(tasks[task])
    return render_task(tasks[task])


EQUIVARIANT_FAMILIES = ("qnn-so3", "qnn-se3-dual", "qnn-cl3")


def render_summary(tasks):
    """One row per task: the unaugmented equivariant arm against the best baselines.

    The equivariant side is restricted to arms trained without augmentation
    (the `+ aug` equivariant arms are step-count controls with K times more
    gradient steps), while the baseline side may use any augmentation budget.
    The comparison therefore favours the baseline.
    """
    lines = ["| Task | Primary metric | Best equivariant QNN, no augmentation | Best baseline, no augmentation | "
             "Best baseline, augmented | Best baseline vs equivariant |",
             "|---|---|---|---|---|---:|"]
    for task, records in tasks.items():
        first = records[0]
        if first["group"] == "scaling":
            continue
        primary, lower = first["primary"], first["lower_is_better"]

        def best(pool):
            pool = [r for r in pool if primary in r["metrics"]]
            if not pool:
                return None
            pick = min if lower else max
            return pick(pool, key=lambda r: r["metrics"][primary]["mean"])

        def is_equivariant(r):
            return r["family"] in EQUIVARIANT_FAMILIES

        # Non-learned references compete as unaugmented baselines.
        column_keys = [key for key, _ in columns_for(task)]
        references = []
        for keys, label in REFERENCES.get(task, []):
            summary = first["metrics"].get(keys[column_keys.index(primary)])
            if summary is not None:
                references.append({"label": label, "family": "reference", "augment": 1,
                                   "metrics": {primary: summary}})

        equivariant = best([r for r in records if is_equivariant(r) and r["augment"] == 1])
        plain = best([r for r in records if not is_equivariant(r) and r["augment"] == 1] + references)
        augmented = best([r for r in records if not is_equivariant(r) and r["augment"] > 1])

        def show(r):
            return "-" if r is None else "%s (`%s`)" % (cell(r["metrics"][primary]), r["label"])

        ratio = "-"
        reference = best([r for r in (plain, augmented) if r is not None])
        if equivariant is not None and reference is not None:
            e = equivariant["metrics"][primary]["mean"]
            b = reference["metrics"][primary]["mean"]
            if lower:
                ratio = "`%.1fx` error" % (b / e) if e > 0.0 else "-"
            else:
                ratio = "`%+.1f` points" % (b - e)
        lines.append("| %s | `%s` (%s) | %s | %s | %s | %s |" % (
            first["title"], primary, "lower is better" if lower else "higher is better",
            show(equivariant), show(plain), show(augmented), ratio))
    return "\n".join(lines) + (
        "\n\nMean ± 95% CI over the seeds of each task. Each cell is the best arm of its kind, chosen on the "
        "reported metric itself, so the table is a description of the runs and not a test. The equivariant column "
        "only admits arms trained without augmentation; the baseline columns admit every baseline arm, including "
        "the non-learned references and the arms with up to 32 times more gradient steps. The last column compares "
        "the better of the two baseline cells with the equivariant cell: an error ratio above `1.0x` (or a negative "
        "point difference) means the equivariant arm is ahead, a ratio below `1.0x` (or a positive difference) "
        "means a baseline is ahead.")


def by_task(records):
    tasks = {}
    for r in records:
        tasks.setdefault(r["task"], []).append(r)
    return tasks


BLOCK = re.compile(r"(<!-- BEGIN GENERATED: (\S+) -->\n)(.*?)(<!-- END GENERATED: \2 -->)", re.S)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", required=True)
    parser.add_argument("--doc")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compact")
    parser.add_argument("--task")
    args = parser.parse_args()

    records = load(args.json)
    if not records:
        sys.stderr.write("ERROR: no benchmark records in %s\n" % args.json)
        return 1
    tasks = by_task(records)

    if args.compact:
        with open(args.compact, "w", encoding="utf-8") as fh:
            for r in records:
                for group in ("metrics", "cost", "symmetry"):
                    for key, summary in r[group].items():
                        # Per-seed training times stay: the CPU-vs-CUDA table needs them.
                        if (group, key) != ("cost", "train_ms"):
                            summary.pop("values", None)
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        print("wrote %s: %d records" % (args.compact, len(records)))
        return 0

    if args.task:
        if args.task not in tasks:
            sys.stderr.write("ERROR: no records for task %s\n" % args.task)
            return 1
        print(render_block(args.task, tasks))
        return 0

    if not args.doc or args.write == args.check:
        parser.error("--doc with exactly one of --write / --check is required")

    with open(args.doc, "r", encoding="utf-8") as fh:
        text = fh.read()
    problems = []
    seen = set()

    def replace(match):
        task = match.group(2)
        if task == "summary":
            rendered = render_summary(tasks) + "\n"
        elif task not in tasks:
            problems.append("no benchmark records for documented task '%s'" % task)
            return match.group(0)
        else:
            seen.add(task)
            rendered = render_block(task, tasks) + "\n"
        if match.group(3) != rendered:
            problems.append("table for '%s' differs from the benchmark JSON" % task)
        return match.group(1) + rendered + match.group(4)

    updated = BLOCK.sub(replace, text)
    missing = sorted(set(tasks) - seen)
    if args.write:
        absent = [p for p in problems if p.startswith("no benchmark")]
        for p in absent:
            sys.stderr.write("ERROR: %s\n" % p)
        with open(args.doc, "w", encoding="utf-8") as fh:
            fh.write(updated)
        print("rendered %d tables into %s" % (len(seen), args.doc))
        for task in missing:
            print("note: task '%s' has records but no block in the document" % task)
        return 1 if absent else 0

    for task in missing:
        problems.append("task '%s' has benchmark records but no documented table" % task)
    if problems:
        for p in problems:
            print("MISMATCH: %s" % p)
        print("FAIL: %d problem(s); run render_tables.py --write after regenerating the benchmark JSON." % len(problems))
        return 1
    print("PASS: %d documented tables match the benchmark JSON (%d records)." % (len(seen), len(records)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
