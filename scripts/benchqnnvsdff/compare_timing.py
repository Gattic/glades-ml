#!/usr/bin/env python3
"""Compare the timings of two builds on QNN-vs-DFF benchmark JSON Lines files.

Usage:
  compare_timing.py --baseline B1.json [B2.json ...] --candidate C1.json [C2.json ...]

Every file is one `scripts/benchqnnvsdff.sh --tasks all --json` run. Each
(task, model) record is timed by the median over the runs of its side, and the
table reports candidate / baseline - 1 for training time (`train_ms_mean`) and
prediction time (`predict_sample_us`) as minimum / median / maximum over the
records of a group. The `TYPE_DFF` records do not run the code under test and
serve as the control for machine drift between the two sides.

The two builds must be numerically identical: the deterministic fields of the
first baseline run and the first candidate run are compared first
(compare_results.py), and any difference is an error.

Prints a Markdown table. Exit codes: 0 = table printed, 1 = the builds differ
numerically or the files do not cover the same records, 2 = usage error.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_results  # noqa: E402

# (row title, task-name prefixes); a record belongs to the first matching row.
TASK_GROUPS = [
    ("XOR and parity", ("xor", "parity")),
    ("Iris and Wine", ("iris", "wine")),
    ("Dow Jones OHLC", ("dow_ohlc",)),
    ("Tier 1", ("so3_",)),
    ("Tier 2", ("mol_", "orbital_")),
]
FIELDS = ("train_ms_mean", "predict_sample_us")


def median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def side_timings(paths):
    """{(task, model_id): {field: median over runs}} plus the labels."""
    runs = [compare_results.load(path) for path in paths]
    keys = set(runs[0])
    for path, run in zip(paths, runs):
        if set(run) != keys:
            raise ValueError("%s does not cover the same records as %s" % (path, paths[0]))
    timings = {}
    for key in keys:
        timings[key] = dict((field, median([run[key][field] for run in runs])) for field in FIELDS)
    labels = dict((key, runs[0][key]["label"]) for key in keys)
    return runs[0], timings, labels


def spread(ratios):
    return "`%+.1f%%` / `%+.1f%%` / `%+.1f%%`" % (
        100.0 * (min(ratios) - 1.0), 100.0 * (median(ratios) - 1.0), 100.0 * (max(ratios) - 1.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--candidate", nargs="+", required=True)
    args = parser.parse_args()

    try:
        base_first, base, labels = side_timings(args.baseline)
        cand_first, cand, _ = side_timings(args.candidate)
    except ValueError as exc:
        sys.stderr.write("ERROR: %s\n" % exc)
        return 1
    if set(base) != set(cand):
        sys.stderr.write("ERROR: baseline and candidate do not cover the same records\n")
        return 1

    differing = 0
    for key in sorted(base_first):
        for field, value in base_first[key].items():
            if field not in compare_results.NON_DETERMINISTIC and cand_first[key].get(field) != value:
                differing += 1
    if differing:
        sys.stderr.write("ERROR: the builds are not numerically identical (%d fields differ); "
                         "see compare_results.py\n" % differing)
        return 1

    def is_dff(key):
        return labels[key].startswith("DFF")

    def ratios(keys, field):
        return [cand[key][field] / base[key][field] for key in keys]

    rows = []
    qnn_keys = sorted(key for key in base if not is_dff(key))
    dff_keys = sorted(key for key in base if is_dff(key))
    grouped = set()
    for title, prefixes in TASK_GROUPS:
        keys = [key for key in qnn_keys if key[0].startswith(prefixes) and key not in grouped]
        grouped.update(keys)
        if keys:
            rows.append(("`TYPE_QNN`: %s" % title, keys))
    ungrouped = [key for key in qnn_keys if key not in grouped]
    if ungrouped:
        rows.append(("`TYPE_QNN`: other tasks", ungrouped))
    rows.append(("`TYPE_QNN`: all records", qnn_keys))
    rows.append(("`TYPE_DFF`: all records (control)", dff_keys))

    print("| Records | Count | Training time, min / median / max | Prediction time, min / median / max |")
    print("|---|---:|---|---|")
    for title, keys in rows:
        if keys:
            print("| %s | %d | %s | %s |" % (title, len(keys), spread(ratios(keys, "train_ms_mean")),
                                           spread(ratios(keys, "predict_sample_us"))))
    print("")
    print("Candidate against baseline, %d and %d runs; each record is timed by the median over the runs of its "
          "side. Negative values mean the candidate is faster. All %d records are numerically identical on both "
          "sides." % (len(args.candidate), len(args.baseline), len(base)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
