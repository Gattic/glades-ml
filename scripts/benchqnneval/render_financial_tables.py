#!/usr/bin/env python3
"""Render financial QNN-vs-DFF benchmark tables from JSON Lines + manifest baselines.

Every block between
    <!-- BEGIN GENERATED: <block> -->
    <!-- END GENERATED: <block> -->
in docs/qnn-financial-benchmarks.md is generated deterministically from the
committed snapshot unit-tests/data/qnn_financial_benchmark.json.

Usage:
  render_financial_tables.py --json RESULTS --manifest MANIFEST --compact SNAPSHOT
  render_financial_tables.py --json SNAPSHOT --doc DOC --write
  render_financial_tables.py --json SNAPSHOT --doc DOC --check

Standard library only.
"""

import argparse
import json
import math
import random
import re
import sys

TASK_COLUMNS = {
    "fin_spy_vol": [
        ("raw_rmse", "OOS RMSE (log-RV)"),
        ("qlike", "QLIKE"),
        ("raw_r2", "R^2 OOS"),
    ],
    "fin_btc_vol": [
        ("raw_rmse", "OOS RMSE (log-RV)"),
        ("qlike", "QLIKE"),
        ("raw_r2", "R^2 OOS"),
    ],
    "fin_spy_ohlc4": [
        ("raw_rmse_bps", "4D RMSE [bps]"),
        ("raw_r2", "R^2 OOS"),
        ("valid_bar_pct", "Valid OHLC [%]"),
    ],
    "fin_btc_ohlc4": [
        ("raw_rmse_bps", "4D RMSE [bps]"),
        ("raw_r2", "R^2 OOS"),
        ("valid_bar_pct", "Valid OHLC [%]"),
    ],
    "fin_xasset4_ret": [
        ("mean_ic", "Mean IC"),
        ("mean_rank_ic", "Rank IC"),
        ("raw_rmse_bps", "RMSE [bps]"),
        ("dir_acc_pct", "Dir [%]"),
        ("sharpe_gross", "Sharpe (0bp)"),
        ("sharpe_5bps", "Sharpe (5bp)"),
        ("sharpe_10bps", "Sharpe (10bp)"),
    ],
    "fin_xasset4_vol": [
        ("raw_rmse", "4D RMSE (log-RV)"),
        ("qlike", "QLIKE"),
        ("raw_r2", "R^2 OOS"),
    ],
}

TASK_TITLES = {
    "fin_spy_vol": "SPY 5m 1h Volatility",
    "fin_btc_vol": "BTC-USD 5m 1h Volatility",
    "fin_spy_ohlc4": "SPY 5m Next-Bar OHLC4",
    "fin_btc_ohlc4": "BTC-USD 5m Next-Bar OHLC4",
    "fin_xasset4_ret": "4-Asset 30m Returns",
    "fin_xasset4_vol": "4-Asset 1h Volatility",
}

SCALE_TASKS = [
    ("fin_btc_scale_10k", "10k"),
    ("fin_btc_scale_50k", "50k"),
    ("fin_btc_scale_200k", "200k"),
    ("fin_btc_scale_800k", "800k"),
]


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("{"):
                records.append(json.loads(line))
    return records


def summarize(vals):
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0, "values": []}
    mean = sum(vals) / n
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95": 0.0, "n": 1, "values": list(vals)}
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    t_table = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ]
    dof = n - 1
    t_val = t_table[dof - 1] if dof <= 30 else 1.960
    ci95 = t_val * sd / math.sqrt(n)
    return {"mean": mean, "std": sd, "ci95": ci95, "n": n, "values": list(vals)}


def manifest_to_baseline_records(manifest):
    """Convert manifest.json statistical baselines into synthetic JSONL records."""
    out = []
    datasets = manifest.get("datasets", {})
    for task, info in datasets.items():
        if task not in TASK_COLUMNS:
            continue
        b = info.get("baselines", {})
        prim_key = TASK_COLUMNS[task][0][0]
        lower = (task != "fin_xasset4_ret")

        def make_rec(arm_id, label, fold_list, metric_map):
            metrics = {}
            for mkey, (src_key, scale) in metric_map.items():
                vals = [f[src_key] * scale for f in fold_list if src_key in f]
                if vals:
                    metrics[mkey] = summarize(vals)
            return {
                "task": task,
                "group": "financial",
                "title": TASK_TITLES.get(task, task),
                "arm": arm_id,
                "label": label,
                "family": "baseline",
                "primary": prim_key,
                "lower_is_better": lower,
                "seeds": len(fold_list),
                "failed_seeds": 0,
                "epochs": 0,
                "batch": 0,
                "optimizer": "analytic",
                "lr": 0.0,
                "n_train": info["n_rows"],
                "n_test": 0,
                "params_active": 0,
                "params_stored": 0,
                "flops_forward": 0,
                "split": f"purged expanding walk-forward (5 folds, eval=test, purge={info['purge_gap']})",
                "metrics": metrics,
                "cost": {"train_ms": {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 1}},
                "symmetry": {},
            }

        if task in ("fin_spy_vol", "fin_btc_vol"):
            mm = {"raw_rmse": ("test_rmse", 1.0), "raw_r2": ("test_r2", 1.0), "qlike": ("test_qlike", 1.0)}
            out.append(make_rec("stat_pers_lag12", "Persistence (lag-12 RV)", b["persistence_lag12"]["per_fold"], mm))
            out.append(make_rec("stat_har_rv", "HAR-RV (1/12/78-bar OLS)", b["har_rv"]["per_fold"], mm))
            out.append(make_rec("stat_ridge", "Ridge (val-tuned L2)", b["ridge"]["per_fold"], mm))
        elif task in ("fin_spy_ohlc4", "fin_btc_ohlc4"):
            mm_m = {"raw_rmse_bps": ("test_rmse", 10000.0), "raw_rmse": ("test_rmse", 1.0), "raw_r2": ("test_r2", 1.0)}
            mm_r = dict(mm_m)
            mm_r["valid_bar_pct"] = ("valid_bar_pct", 1.0)
            out.append(make_rec("stat_train_mean", "Train-mean baseline", b["train_mean"]["per_fold"], mm_m))
            out.append(make_rec("stat_ridge", "Ridge (val-tuned L2)", b["ridge"]["per_fold"], mm_r))
        elif task == "fin_xasset4_ret":
            mm_z = {"raw_rmse_bps": ("test_rmse", 10000.0), "raw_rmse": ("test_rmse", 1.0), "raw_r2": ("test_r2", 1.0)}
            mm_r = {
                "mean_ic": ("mean_ic", 1.0),
                "raw_rmse_bps": ("test_rmse", 10000.0),
                "raw_rmse": ("test_rmse", 1.0),
                "raw_r2": ("test_r2", 1.0),
                "dir_acc_pct": ("dir_acc_pct", 1.0),
            }
            out.append(make_rec("stat_zero", "Zero-return baseline", b["zero"]["per_fold"], mm_z))
            out.append(make_rec("stat_ridge", "Ridge (val-tuned L2)", b["ridge"]["per_fold"], mm_r))
        elif task == "fin_xasset4_vol":
            mm = {"raw_rmse": ("test_rmse", 1.0), "raw_r2": ("test_r2", 1.0), "qlike": ("test_qlike", 1.0)}
            out.append(make_rec("stat_pers_lag12", "Persistence (lag-12 RV)", b["persistence_lag12"]["per_fold"], mm))
            out.append(make_rec("stat_ridge", "Ridge (val-tuned L2)", b["ridge"]["per_fold"], mm))
    return out


def compact_record(rec):
    """Keep summaries + primary metric values (for paired tests) + train_ms values."""
    out = dict(rec)
    prim = rec.get("primary", "")
    new_m = {}
    for k, v in rec.get("metrics", {}).items():
        if isinstance(v, dict):
            item = {"mean": v["mean"], "std": v["std"], "ci95": v["ci95"], "n": v["n"]}
            if k == prim and "values" in v:
                item["values"] = v["values"]
            new_m[k] = item
        else:
            new_m[k] = v
    out["metrics"] = new_m

    new_c = {}
    for k, v in rec.get("cost", {}).items():
        if isinstance(v, dict):
            item = {"mean": v["mean"], "std": v["std"], "ci95": v["ci95"], "n": v["n"]}
            if k == "train_ms" and "values" in v:
                item["values"] = v["values"]
            new_c[k] = item
        else:
            new_c[k] = v
    out["cost"] = new_c
    return out


def fmt_num(v, key=""):
    if v is None:
        return "-"
    if key in ("dir_acc_pct", "valid_bar_pct"):
        return f"{v:.2f}"
    if key in ("raw_rmse_bps",):
        return f"{v:.2f}"
    if key in ("mean_ic", "mean_rank_ic", "raw_r2"):
        return f"{v:.4f}"
    if key in ("sharpe_gross", "sharpe_5bps", "sharpe_10bps"):
        return f"{v:+.2f}"
    a = abs(v)
    if a == 0.0:
        return "0"
    if a >= 1000.0:
        return f"{v:.0f}"
    if a >= 100.0:
        return f"{v:.1f}"
    if a >= 10.0:
        return f"{v:.2f}"
    if a >= 1.0:
        return f"{v:.3f}"
    return f"{v:.4f}"


def fmt_cell(summary, key=""):
    if not summary:
        return "-"
    m = fmt_num(summary["mean"], key)
    if summary.get("n", 0) > 1 and summary.get("ci95", 0.0) > 0.0:
        c = fmt_num(summary["ci95"], key)
        if key in ("sharpe_gross", "sharpe_5bps", "sharpe_10bps"):
            c = f"{summary['ci95']:.2f}"
        return f"{m} ± {c}"
    return m


def paired_bootstrap_p(a_vals, b_vals, n_boot=10000, seed=20261201):
    """Two-sided paired bootstrap p-value testing H0: mean(a - b) == 0."""
    n = min(len(a_vals), len(b_vals))
    if n < 2:
        return 1.0, 0.0
    diffs = [a_vals[i] - b_vals[i] for i in range(n)]
    obs = sum(diffs) / n
    if obs == 0.0:
        return 1.0, 0.0
    # Center diffs under H0
    centered = [d - obs for d in diffs]
    rng = random.Random(seed)
    ge = 0
    abs_obs = abs(obs)
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += centered[rng.randrange(n)]
        if abs(s / n) >= abs_obs:
            ge += 1
    return (ge + 1.0) / (n_boot + 1.0), obs


def fold_averaged(vals, n_folds=5):
    """Average repeated seeds within each fold for conservative fold-level testing."""
    if len(vals) < n_folds:
        return list(vals)
    buckets = [[] for _ in range(n_folds)]
    for i, v in enumerate(vals):
        buckets[i % n_folds].append(v)
    return [sum(b) / len(b) for b in buckets if b]


def render_task_table(records, task):
    cols = TASK_COLUMNS[task]
    rows = [r for r in records if r["task"] == task]
    if not rows:
        return f"_No records for `{task}`._"
    prim = rows[0]["primary"]
    lower = rows[0]["lower_is_better"]

    # Order: statistical baselines first, then neural arms sorted by primary metric
    baselines = [r for r in rows if r["family"] == "baseline"]
    neural = [r for r in rows if r["family"] != "baseline"]
    neural.sort(key=lambda r: r["metrics"].get(prim, {}).get("mean", 1e9 if lower else -1e9), reverse=not lower)

    # Identify best neural arm primary value for Pareto marking
    ordered = baselines + neural

    hdr = ["Arm", "Opt", "Params", "FLOPs"] + [title for _, title in cols] + ["Train [s]"]
    sep = ["---", "---", "---:", "---:"] + ["---:"] * len(cols) + ["---:"]
    lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(sep) + " |"]

    for r in ordered:
        params = "-" if r["family"] == "baseline" else f"{int(r['params_active']):,}"
        flops = "-" if r["family"] == "baseline" else f"{int(r['flops_forward']):,}"
        opt = r.get("optimizer", "-")
        ms = r.get("cost", {}).get("train_ms", {}).get("mean", 0.0)
        t_str = "-" if r["family"] == "baseline" else f"{ms / 1000.0:.2f}"
        vals = [fmt_cell(r["metrics"].get(k), k) for k, _ in cols]
        lines.append("| " + " | ".join([r["label"], opt, params, flops] + vals + [t_str]) + " |")
    return "\n".join(lines)


def render_summary_table(records):
    hdr = [
        "Task",
        "Primary",
        "Best Stat Baseline",
        "Best QNN (AdamW)",
        "DFF [param=] (AdamW)",
        "DFF [width=] (AdamW)",
        "QNN vs DFF [param=]",
    ]
    sep = ["---", "---", "---:", "---:", "---:", "---:", "---"]
    lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(sep) + " |"]

    for task in TASK_COLUMNS:
        rows = [r for r in records if r["task"] == task]
        if not rows:
            continue
        prim = rows[0]["primary"]
        lower = rows[0]["lower_is_better"]

        def pick_best(cands):
            cands = [r for r in cands if prim in r.get("metrics", {})]
            if not cands:
                return None
            cands.sort(key=lambda r: r["metrics"][prim]["mean"], reverse=not lower)
            return cands[0]

        best_stat = pick_best([r for r in rows if r["family"] == "baseline"])
        best_qnn = pick_best([r for r in rows if r["family"].startswith("qnn")
                              and "perm" not in r["arm"] and r["optimizer"] == "adamw"])
        dff_p = next((r for r in rows if r["arm"] == "dff_param_adamw"), None)
        dff_w = next((r for r in rows if r["arm"] == "dff_width_adamw"), None)

        stat_s = f"{fmt_num(best_stat['metrics'][prim]['mean'], prim)} ({best_stat['label'].split('(')[0].strip()})" if best_stat else "-"
        qnn_s = f"{fmt_cell(best_qnn['metrics'][prim], prim)} ({best_qnn['arm'].replace('_adamw', '')})" if best_qnn else "-"
        dffp_s = fmt_cell(dff_p["metrics"][prim], prim) if dff_p else "-"
        dffw_s = fmt_cell(dff_w["metrics"][prim], prim) if dff_w else "-"

        verdict = "-"
        if best_qnn and dff_p:
            qv = best_qnn["metrics"][prim].get("values", [])
            dv = dff_p["metrics"][prim].get("values", [])
            p_val, delta = paired_bootstrap_p(qv, dv)
            better = (delta < 0.0) if lower else (delta > 0.0)
            rel = (delta / abs(dff_p["metrics"][prim]["mean"]) * 100.0) if abs(dff_p["metrics"][prim]["mean"]) > 1e-12 else 0.0
            tag = "QNN" if (better and p_val < 0.05) else ("DFF" if ((not better) and p_val < 0.05) else "Tie")
            verdict = f"{tag} ({delta:+.4f}, p={p_val:.3f})"

        lines.append("| " + " | ".join([
            TASK_TITLES[task], prim, stat_s, qnn_s, dffp_s, dffw_s, verdict
        ]) + " |")
    return "\n".join(lines)


def render_perm_ablation(records):
    hdr = ["Task", "Canonical (r,i,j,k)", "Perm1 (i,r,j,k)", "Perm2 (i,j,k,r)", "Delta Perm1 (p)", "Delta Perm2 (p)"]
    sep = ["---", "---:", "---:", "---:", "---:", "---:"]
    lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(sep) + " |"]

    for task in ("fin_spy_vol", "fin_spy_ohlc4", "fin_xasset4_ret"):
        rows = {r["arm"]: r for r in records if r["task"] == task}
        base = rows.get("qnn_std_split_adamw")
        p1 = rows.get("qnn_std_split_perm1")
        p2 = rows.get("qnn_std_split_perm2")
        if not (base and p1 and p2):
            continue
        prim = base["primary"]
        b_vals = base["metrics"][prim].get("values", [])
        p1_vals = p1["metrics"][prim].get("values", [])
        p2_vals = p2["metrics"][prim].get("values", [])
        pv1, d1 = paired_bootstrap_p(p1_vals, b_vals)
        pv2, d2 = paired_bootstrap_p(p2_vals, b_vals)
        lines.append("| " + " | ".join([
            TASK_TITLES[task],
            fmt_cell(base["metrics"][prim], prim),
            fmt_cell(p1["metrics"][prim], prim),
            fmt_cell(p2["metrics"][prim], prim),
            f"{d1:+.4f} (p={pv1:.3f})",
            f"{d2:+.4f} (p={pv2:.3f})",
        ]) + " |")
    return "\n".join(lines)


def render_significance(records):
    hdr = [
        "Task",
        "Comparison (A vs B)",
        "Mean Diff (A - B)",
        "Paired 25-run p",
        "Fold-level 5-fold p",
        "Folds Won by A",
    ]
    sep = ["---", "---", "---:", "---:", "---:", "---:"]
    lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(sep) + " |"]

    pairs = [
        ("qnn_std_split_adamw", "dff_param_adamw", "QNN-Std Split vs DFF [param=] (AdamW)"),
        ("qnn_std_split_adamw", "dff_width_adamw", "QNN-Std Split vs DFF [width=] (AdamW)"),
        ("qnn_std_split_sgdm", "dff_param_sgdm", "QNN-Std Split vs DFF [param=] (SGD+M)"),
        ("qnn_std_split_adamw", "qnn_so3_polar_adamw", "QNN-Std Split vs QNN-SO3-Equiv (neg ctrl)"),
    ]
    for task in TASK_COLUMNS:
        rows = {r["arm"]: r for r in records if r["task"] == task}
        for a_id, b_id, label in pairs:
            ra = rows.get(a_id)
            rb = rows.get(b_id)
            if not (ra and rb):
                continue
            prim = ra["primary"]
            lower = ra["lower_is_better"]
            va = ra["metrics"][prim].get("values", [])
            vb = rb["metrics"][prim].get("values", [])
            if not va or not vb:
                continue
            p25, d25 = paired_bootstrap_p(va, vb)
            fa = fold_averaged(va, 5)
            fb = fold_averaged(vb, 5)
            p5, _ = paired_bootstrap_p(fa, fb)
            wins = sum(1 for x, y in zip(fa, fb) if (x < y if lower else x > y))
            lines.append("| " + " | ".join([
                TASK_TITLES[task],
                label,
                f"{d25:+.4f}",
                f"{p25:.4f}",
                f"{p5:.4f}",
                f"{wins}/{len(fa)}",
            ]) + " |")
    return "\n".join(lines)


def render_scale_table(records):
    hdr = ["N (1m bars)", "Arm", "Params", "Train [s] (First / Later)", "Samples/s (Later)", "Peak RSS [MB]", "4D RMSE [bps]", "Valid OHLC [%]"]
    sep = ["---:", "---", "---:", "---:", "---:", "---:", "---:", "---:"]
    lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(sep) + " |"]

    for tname, n_lbl in SCALE_TASKS:
        rows = [r for r in records if r["task"] == tname]
        for r in rows:
            ms_vals = r.get("cost", {}).get("train_ms", {}).get("values", [])
            if not ms_vals:
                m_ms = r.get("cost", {}).get("train_ms", {}).get("mean", 0.0)
                first_s = m_ms / 1000.0
                later_s = first_s
            else:
                first_s = ms_vals[0] / 1000.0
                later_s = (sum(ms_vals[1:]) / len(ms_vals[1:]) / 1000.0) if len(ms_vals) > 1 else first_s
            total_samples = r.get("n_train", 0) * r.get("epochs", 1)
            sps = (total_samples / later_s) if later_s > 1e-6 else 0.0
            rss = r["metrics"].get("peak_rss_mb", {}).get("mean", 0.0)
            rmse_s = fmt_cell(r["metrics"].get("raw_rmse_bps"), "raw_rmse_bps")
            val_s = fmt_cell(r["metrics"].get("valid_bar_pct"), "valid_bar_pct")
            t_col = f"{first_s:.2f} / {later_s:.2f}" if len(ms_vals) > 1 else f"{first_s:.2f}"
            lines.append("| " + " | ".join([
                n_lbl, r["label"], f"{int(r['params_active']):,}", t_col,
                f"{sps:,.0f}", f"{rss:.0f}", rmse_s, val_s
            ]) + " |")
    return "\n".join(lines)


def render_block(records, name):
    if name == "summary":
        return render_summary_table(records)
    if name == "perm_ablation":
        return render_perm_ablation(records)
    if name == "significance":
        return render_significance(records)
    if name == "fin_btc_scale":
        return render_scale_table(records)
    if name in TASK_COLUMNS:
        return render_task_table(records, name)
    raise ValueError(f"Unknown generated block: {name}")


BLOCK_RE = re.compile(
    r"(<!-- BEGIN GENERATED: ([a-zA-Z0-9_\-]+) -->\n)(.*?)(<!-- END GENERATED: \2 -->)",
    re.DOTALL,
)


def process_doc(records, doc_path, write_mode):
    with open(doc_path, "r", encoding="utf-8") as fh:
        original = fh.read()
    blocks_seen = 0
    mismatches = []

    def repl(match):
        nonlocal blocks_seen
        blocks_seen += 1
        head, name, body, tail = match.group(1), match.group(2), match.group(3), match.group(4)
        rendered = render_block(records, name) + "\n"
        if body != rendered:
            mismatches.append(name)
        return head + rendered + tail

    updated = BLOCK_RE.sub(repl, original)
    if blocks_seen == 0:
        print(f"ERROR: no GENERATED blocks found in {doc_path}", file=sys.stderr)
        return 1
    if write_mode:
        with open(doc_path, "w", encoding="utf-8") as fh:
            fh.write(updated)
        print(f"Wrote {blocks_seen} generated tables in {doc_path}.")
        return 0
    if mismatches:
        print(f"FAIL: {len(mismatches)} table(s) in {doc_path} differ from JSON: {', '.join(mismatches)}", file=sys.stderr)
        return 1
    print(f"PASS: {blocks_seen} documented financial tables match the benchmark JSON ({len(records)} records).")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Render QNN financial benchmark tables")
    ap.add_argument("--json", required=True, help="Input JSON Lines results or snapshot")
    ap.add_argument("--manifest", default="", help="Optional manifest.json to embed statistical baselines")
    ap.add_argument("--compact", default="", help="Write compact self-contained snapshot JSONL")
    ap.add_argument("--doc", default="", help="Markdown document containing GENERATED markers")
    ap.add_argument("--write", action="store_true", help="Rewrite GENERATED blocks in --doc")
    ap.add_argument("--check", action="store_true", help="Check GENERATED blocks in --doc")
    args = ap.parse_args()

    records = load_jsonl(args.json)
    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        existing_keys = {(r["task"], r["arm"]) for r in records}
        for brec in manifest_to_baseline_records(manifest):
            if (brec["task"], brec["arm"]) not in existing_keys:
                records.append(brec)

    if args.compact:
        with open(args.compact, "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(compact_record(r)) + "\n")
        print(f"Wrote compact snapshot ({len(records)} records) to {args.compact}")

    if args.doc:
        if args.write == args.check:
            print("ERROR: pass exactly one of --write or --check with --doc", file=sys.stderr)
            sys.exit(2)
        sys.exit(process_doc(records, args.doc, args.write))


if __name__ == "__main__":
    main()
