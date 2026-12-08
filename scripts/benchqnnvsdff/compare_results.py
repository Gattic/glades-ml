#!/usr/bin/env python3
"""Compare two QNN-vs-DFF benchmark JSON Lines files for numeric identity.

Usage: compare_results.py BASELINE.json CANDIDATE.json

Every (task, model_id) record must exist in both files and every
deterministic field must be exactly equal. Wall-clock, heap, RSS and
checkpoint-size fields are excluded: they vary between runs or depend on the
checkpoint container format rather than on the training numerics.

Exit codes: 0 = identical, 1 = differences found, 2 = usage error.
"""
import json
import sys

NON_DETERMINISTIC = frozenset([
    "train_ms_mean",
    "train_ms_std",
    "predict_split_us",
    "predict_sample_us",
    "peak_heap_delta_kib",
    "peak_rss_kib",
    "core_state_bytes",
    "weights_bin_bytes",
])


def load(path):
    records = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            # File-backed tasks interleave "[CSV] +path" loader notices.
            if not line.startswith("{"):
                continue
            obj = json.loads(line)
            records[(obj["task"], obj["model_id"])] = obj
    return records


def main(argv):
    if len(argv) != 3:
        sys.stderr.write(__doc__)
        return 2
    base, cand = load(argv[1]), load(argv[2])
    problems = []
    for key in sorted(set(base) | set(cand)):
        if key not in base or key not in cand:
            problems.append("%s/%s: missing from %s" % (key[0], key[1], "baseline" if key not in base else "candidate"))
            continue
        a, b = base[key], cand[key]
        for field in sorted(set(a) | set(b)):
            if field in NON_DETERMINISTIC:
                continue
            if a.get(field) != b.get(field):
                problems.append("%s/%s: %s %r != %r" % (key[0], key[1], field, a.get(field), b.get(field)))
    for line in problems[:60]:
        print(line)
    if len(problems) > 60:
        print("... %d more differences" % (len(problems) - 60))
    print("%d records compared, %d differences" % (len(set(base) & set(cand)), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
