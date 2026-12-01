#!/usr/bin/env python3
"""Prepare stationary, leak-free financial datasets from local ardiem 1m CSVs.

Reads per-day CSV files under database/{Crypto-BTCUSD,SPY,TSLA,XOM,VXX},
enforces header-based parsing, timestamp deduplication, session-boundary
isolation, and OHLC ordering hygiene, then emits compact QFIN binary files
plus a JSON manifest with integrity checks and statistical baselines
(Persistence/Zero, Ridge, and HAR-RV) into artifacts/qnn-datasets/financial/.

Stdlib-only Python 3.
"""

import argparse
import array
import datetime
import json
import math
import os
import struct
import sys
import time

MAGIC = b"QFIN"
VERSION = 1

# Regular trading hours 1m files have median 391 bars/day; gaps > 5 min mark session breaks.
SESSION_GAP_1M_MS = 300_000
# 5m resampled bars: 5 minutes = 300_000 ms; gaps > 10 min mark session breaks.
SESSION_GAP_5M_MS = 600_000
BUCKET_5M_MS = 300_000
EPS_VOL = 1e-12
EPS_RANGE = 1e-6


def parse_symbol_1m(symbol_dir):
    """Load, parse by header, sort, deduplicate, and validate 1m bars for one symbol."""
    if not os.path.isdir(symbol_dir):
        raise FileNotFoundError(f"Missing symbol directory: {symbol_dir}")

    records = {}  # timestamp -> (o, h, l, c, v, nwin, vw)
    raw_rows = 0
    dups = 0
    bad_rows = 0

    for fn in sorted(os.listdir(symbol_dir)):
        p = os.path.join(symbol_dir, fn)
        if not os.path.isfile(p):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            hdr_line = fh.readline().strip()
            if not hdr_line:
                continue
            cols = [c.strip().lower() for c in hdr_line.split(",")]
            try:
                i_ts = cols.index("timestamp")
                i_o = cols.index("open")
                i_h = cols.index("high")
                i_l = cols.index("low")
                i_c = cols.index("close")
                i_v = cols.index("volume")
                i_n = cols.index("numinaggwindow")
                i_vw = cols.index("vw")
            except ValueError as exc:
                raise RuntimeError(f"Unexpected header in {p}: {hdr_line}") from exc

            max_idx = max(i_ts, i_o, i_h, i_l, i_c, i_v, i_n, i_vw)
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) <= max_idx:
                    bad_rows += 1
                    continue
                try:
                    ts = int(parts[i_ts])
                    o = float(parts[i_o])
                    h = float(parts[i_h])
                    l = float(parts[i_l])
                    c = float(parts[i_c])
                    v = float(parts[i_v])
                    nwin = float(parts[i_n])
                    vw = float(parts[i_vw])
                except ValueError:
                    bad_rows += 1
                    continue

                raw_rows += 1
                if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c)
                        and math.isfinite(v) and math.isfinite(vw)):
                    bad_rows += 1
                    continue
                if o <= 0.0 or h <= 0.0 or l <= 0.0 or c <= 0.0:
                    bad_rows += 1
                    continue
                if l > min(o, c) + 1e-4 or h < max(o, c) - 1e-4 or l > h:
                    bad_rows += 1
                    continue
                # Clamp tiny float32 rounding slack to exact OHLC ordering
                if h < max(o, c):
                    h = max(o, c)
                if l > min(o, c):
                    l = min(o, c)

                if ts in records:
                    dups += 1
                records[ts] = (o, h, l, c, v, nwin, vw)

    sorted_ts = sorted(records.keys())
    bars = [(ts,) + records[ts] for ts in sorted_ts]
    stats = {
        "raw_rows": raw_rows,
        "unique_bars": len(bars),
        "duplicates_dropped": dups,
        "bad_rows_dropped": bad_rows,
        "start_utc": datetime.datetime.fromtimestamp(sorted_ts[0] / 1000.0, datetime.timezone.utc).strftime("%Y-%m-%d") if sorted_ts else "",
        "end_utc": datetime.datetime.fromtimestamp(sorted_ts[-1] / 1000.0, datetime.timezone.utc).strftime("%Y-%m-%d") if sorted_ts else "",
    }
    return bars, stats


def split_sessions(bars, max_gap_ms):
    """Split sorted bars into contiguous intra-session lists."""
    sessions = []
    cur = []
    prev_ts = None
    for b in bars:
        ts = b[0]
        if prev_ts is not None and (ts - prev_ts) > max_gap_ms:
            if cur:
                sessions.append(cur)
            cur = []
        cur.append(b)
        prev_ts = ts
    if cur:
        sessions.append(cur)
    return sessions


def resample_5m_sessions(sessions_1m):
    """Resample each 1m session into exact 5-bar clock-aligned 5m bars."""
    sessions_5m = []
    total_bars = 0
    for sess in sessions_1m:
        buckets = {}
        for b in sess:
            bkey = b[0] // BUCKET_5M_MS
            buckets.setdefault(bkey, []).append(b)
        cur_5m = []
        prev_key = None
        for bkey in sorted(buckets.keys()):
            grp = buckets[bkey]
            # Require full 5-minute bar (all 5 one-minute bars present)
            if len(grp) != 5:
                if cur_5m:
                    sessions_5m.append(cur_5m)
                    cur_5m = []
                prev_key = None
                continue
            if prev_key is not None and (bkey - prev_key) > 2:
                if cur_5m:
                    sessions_5m.append(cur_5m)
                    cur_5m = []
            ts0 = grp[0][0]
            o = grp[0][1]
            h = max(x[2] for x in grp)
            l = min(x[3] for x in grp)
            c = grp[-1][4]
            vol = sum(x[5] for x in grp)
            nwin = sum(x[6] for x in grp)
            if vol > 0.0:
                vw = sum(x[7] * x[5] for x in grp) / vol
            else:
                vw = c
            if h < max(o, c):
                h = max(o, c)
            if l > min(o, c):
                l = min(o, c)
            cur_5m.append((ts0, o, h, l, c, vol, nwin, vw))
            total_bars += 1
            prev_key = bkey
        if cur_5m:
            sessions_5m.append(cur_5m)
    return sessions_5m, total_bars


def bar_quat(prev_c, bar):
    """Stationary OHLC quaternion q_t = (ln(C/C_prev), ln(O/C_prev), ln(H/O), ln(L/O))."""
    _, o, h, l, c, _, _, _ = bar
    rc = math.log(c / prev_c)
    ro = math.log(o / prev_c)
    rh = math.log(h / o)
    rl = math.log(l / o)
    return (rc, ro, rh, rl)


def make_walk_forward_folds(n_rows, purge_gap, num_folds=5):
    """Create 5 chronological expanding-window purged walk-forward folds.

    Divides [0, n_rows) into 7 equal blocks B = n_rows // 7:
      test_f  = [(f+2)*B, (f+3)*B)     (disjoint future blocks across f=0..4)
      val_f   = [test_begin - purge - val_len, test_begin - purge)
      train_f = [0, val_begin - purge)
    """
    if n_rows < 2000:
        raise RuntimeError(f"Dataset too small ({n_rows} rows) for 5 walk-forward folds")
    block = n_rows // 7
    val_len = block // 2
    folds = []
    for f in range(num_folds):
        test_begin = (f + 2) * block
        test_end = (f + 3) * block if f < (num_folds - 1) else n_rows
        val_end = test_begin - purge_gap
        val_begin = val_end - val_len
        train_end = val_begin - purge_gap
        train_begin = 0
        if not (0 <= train_begin < train_end and train_end + purge_gap <= val_begin < val_end
                and val_end + purge_gap <= test_begin < test_end <= n_rows):
            raise RuntimeError(f"Invalid fold {f} geometry for n_rows={n_rows}, purge={purge_gap}")
        folds.append((train_begin, train_end, val_begin, val_end, test_begin, test_end))
    return folds


def write_qfin(path, d_in, d_out, d_aux, purge_gap, folds, x_arr, y_arr, aux_arr, ts_arr):
    n_rows = len(ts_arr)
    assert len(x_arr) == n_rows * d_in
    assert len(y_arr) == n_rows * d_out
    assert len(aux_arr) == n_rows * d_aux

    # Data-hygiene gate: finite values, strict chronological ordering, zero overlap
    for v in x_arr:
        if not math.isfinite(v):
            raise RuntimeError(f"Non-finite X detected in {path}")
    for v in y_arr:
        if not math.isfinite(v):
            raise RuntimeError(f"Non-finite Y detected in {path}")
    for v in aux_arr:
        if not math.isfinite(v):
            raise RuntimeError(f"Non-finite Aux detected in {path}")
    for i in range(1, n_rows):
        if ts_arr[i] <= ts_arr[i - 1]:
            raise RuntimeError(f"Non-monotonic timestamps in {path} at row {i}")
    for fi, (tb, te, vb, ve, sb, se) in enumerate(folds):
        assert ts_arr[te - 1] < ts_arr[vb], f"Train/val timestamp overlap in fold {fi}"
        assert ts_arr[ve - 1] < ts_arr[sb], f"Val/test timestamp overlap in fold {fi}"
        assert vb - te >= purge_gap, f"Train/val purge gap violated in fold {fi}"
        assert sb - ve >= purge_gap, f"Val/test purge gap violated in fold {fi}"

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<IIIIIII", VERSION, n_rows, d_in, d_out, d_aux, len(folds), purge_gap))
        for fold in folds:
            fh.write(struct.pack("<6I", *fold))
        x_arr.tofile(fh)
        y_arr.tofile(fh)
        if d_aux > 0:
            aux_arr.tofile(fh)
        ts_arr.tofile(fh)
    return n_rows


# ---------------------------------------------------------------------------
# Pure-Python linear algebra for exact statistical baselines (Ridge, HAR-RV)
# ---------------------------------------------------------------------------

def solve_linear_system(a_mat, b_vec):
    """Gaussian elimination with partial pivoting for small p x p SPD/linear system."""
    p = len(b_vec)
    m = [list(a_mat[i]) + [b_vec[i]] for i in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            return [0.0] * p
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        inv = 1.0 / m[col][col]
        row_c = m[col]
        for j in range(col, p + 1):
            row_c[j] *= inv
        for r in range(p):
            if r == col:
                continue
            f = m[r][col]
            if f == 0.0:
                continue
            row_r = m[r]
            for j in range(col, p + 1):
                row_r[j] -= f * row_c[j]
    return [m[i][p] for i in range(p)]


def fit_eval_ridge(x_arr, y_arr, d_in, d_out, folds, alphas=(1e-2, 1.0, 10.0, 100.0, 1000.0), max_train_rows=None):
    """Fit Ridge (with intercept, training-fold z-scoring + +-5 sigma clip), tune alpha on val, score test."""
    fold_results = []
    for (tb, te, vb, ve, sb, se) in folds:
        # Optional stride if massive 1m dataset (still chronological, unbiased)
        n_tr = te - tb
        step = 1
        if max_train_rows is not None and n_tr > max_train_rows:
            step = max(1, n_tr // max_train_rows)
        tr_indices = range(tb, te, step)
        nt = len(tr_indices)

        # Compute train mean/std
        mean_x = [0.0] * d_in
        for r in tr_indices:
            base = r * d_in
            for j in range(d_in):
                mean_x[j] += x_arr[base + j]
        inv_nt = 1.0 / nt
        for j in range(d_in):
            mean_x[j] *= inv_nt

        var_x = [0.0] * d_in
        for r in tr_indices:
            base = r * d_in
            for j in range(d_in):
                d = x_arr[base + j] - mean_x[j]
                var_x[j] += d * d
        inv_std_x = [1.0 / max(math.sqrt(v * inv_nt), 1e-8) for v in var_x]

        # Accumulate X^T X and X^T Y (augmented with intercept 1.0 at index d_in)
        p = d_in + 1
        xtx = [[0.0] * p for _ in range(p)]
        xty = [[0.0] * d_out for _ in range(p)]
        z = [0.0] * p
        z[d_in] = 1.0
        for r in tr_indices:
            xb = r * d_in
            yb = r * d_out
            for j in range(d_in):
                v = (x_arr[xb + j] - mean_x[j]) * inv_std_x[j]
                if v > 5.0:
                    v = 5.0
                elif v < -5.0:
                    v = -5.0
                z[j] = v
            for i in range(p):
                zi = z[i]
                row_i = xtx[i]
                for j in range(i, p):
                    row_i[j] += zi * z[j]
                xty_i = xty[i]
                for k in range(d_out):
                    xty_i[k] += zi * y_arr[yb + k]
        for i in range(p):
            for j in range(i):
                xtx[i][j] = xtx[j][i]

        def solve_for_alpha(alpha):
            a_reg = [row[:] for row in xtx]
            # Do not penalize intercept (index d_in)
            for j in range(d_in):
                a_reg[j][j] += alpha * nt / 1000.0
            weights = []
            for k in range(d_out):
                rhs = [xty[i][k] for i in range(p)]
                weights.append(solve_linear_system(a_reg, rhs))
            return weights  # [d_out][p]

        def eval_split(weights, begin, end):
            n_ev = end - begin
            sse = 0.0
            y_sum = [0.0] * d_out
            preds = []
            for r in range(begin, end):
                yb = r * d_out
                for k in range(d_out):
                    y_sum[k] += y_arr[yb + k]
            y_mean = [s / n_ev for s in y_sum]
            sst = 0.0
            for r in range(begin, end):
                xb = r * d_in
                yb = r * d_out
                for j in range(d_in):
                    v = (x_arr[xb + j] - mean_x[j]) * inv_std_x[j]
                    if v > 5.0:
                        v = 5.0
                    elif v < -5.0:
                        v = -5.0
                    z[j] = v
                pr = []
                for k in range(d_out):
                    wk = weights[k]
                    pred = wk[d_in]
                    for j in range(d_in):
                        pred += wk[j] * z[j]
                    yt = y_arr[yb + k]
                    err = pred - yt
                    sse += err * err
                    dy = yt - y_mean[k]
                    sst += dy * dy
                    pr.append(pred)
                preds.append(pr)
            rmse = math.sqrt(sse / (n_ev * d_out))
            r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
            return rmse, r2, preds

        best_alpha = alphas[0]
        best_val_rmse = float("inf")
        best_w = None
        for alpha in alphas:
            w = solve_for_alpha(alpha)
            v_rmse, _, _ = eval_split(w, vb, ve)
            if v_rmse < best_val_rmse:
                best_val_rmse = v_rmse
                best_alpha = alpha
                best_w = w
        t_rmse, t_r2, t_preds = eval_split(best_w, sb, se)
        fold_results.append({
            "alpha": best_alpha,
            "val_rmse": best_val_rmse,
            "test_rmse": t_rmse,
            "test_r2": t_r2,
            "test_preds": t_preds,
        })
    return fold_results


def eval_vol_extra(y_arr, sb, se, preds):
    """Compute QLIKE on variance exp(2*y) for 1D log-RV predictions."""
    n = se - sb
    qlike = 0.0
    for idx, r in enumerate(range(sb, se)):
        yt = y_arr[r]
        yp = preds[idx][0]
        # Clamp extreme log-vol predictions to avoid overflow
        diff = max(-15.0, min(15.0, 2.0 * (yt - yp)))
        ratio = math.exp(diff)
        qlike += ratio - diff - 1.0
    return qlike / n


def eval_ohlc4_validity(preds):
    """Check fraction of predicted stationary OHLC4 tuples satisfying L <= O,C <= H."""
    valid = 0
    for p in preds:
        rc, ro, rh, rl = p[0], p[1], p[2], p[3]
        if rh >= -1e-7 and rl <= 1e-7 and (ro + rh) >= rc - 1e-7 and (ro + rl) <= rc + 1e-7:
            valid += 1
    return 100.0 * valid / max(1, len(preds))


def eval_xasset_ic(y_arr, d_out, sb, se, preds):
    """Mean per-asset Pearson IC and directional accuracy across 4 assets."""
    n = se - sb
    ics = []
    dir_hits = 0
    dir_tot = 0
    for k in range(d_out):
        mp = sum(preds[i][k] for i in range(n)) / n
        mt = sum(y_arr[(sb + i) * d_out + k] for i in range(n)) / n
        cov = 0.0
        vp = 0.0
        vt = 0.0
        for i in range(n):
            dp = preds[i][k] - mp
            dt = y_arr[(sb + i) * d_out + k] - mt
            cov += dp * dt
            vp += dp * dp
            vt += dt * dt
            yt = y_arr[(sb + i) * d_out + k]
            if yt != 0.0:
                dir_tot += 1
                if (preds[i][k] > 0.0) == (yt > 0.0):
                    dir_hits += 1
        ic = cov / math.sqrt(vp * vt) if (vp > 1e-18 and vt > 1e-18) else 0.0
        ics.append(ic)
    return sum(ics) / len(ics), (100.0 * dir_hits / max(1, dir_tot))


def eval_har_rv(aux_arr, y_arr, folds):
    """HAR-RV OLS on 3 lags [rv_1bar, rv_12bar, rv_78bar] stored in aux_arr."""
    fold_metrics = []
    for (tb, te, vb, ve, sb, se) in folds:
        # Fit OLS on [tb, te) using 3 HAR lags + intercept
        p = 4
        xtx = [[0.0] * p for _ in range(p)]
        xty = [0.0] * p
        for r in range(tb, te):
            ab = r * 3
            z = [aux_arr[ab], aux_arr[ab + 1], aux_arr[ab + 2], 1.0]
            yt = y_arr[r]
            for i in range(p):
                zi = z[i]
                for j in range(p):
                    xtx[i][j] += zi * z[j]
                xty[i] += zi * yt
        for j in range(3):
            xtx[j][j] += 1e-6
        w = solve_linear_system(xtx, xty)

        # Evaluate test
        n_ev = se - sb
        y_mean = sum(y_arr[r] for r in range(sb, se)) / n_ev
        sse = 0.0
        sst = 0.0
        qlike = 0.0
        for r in range(sb, se):
            ab = r * 3
            yp = w[0] * aux_arr[ab] + w[1] * aux_arr[ab + 1] + w[2] * aux_arr[ab + 2] + w[3]
            yt = y_arr[r]
            sse += (yp - yt) ** 2
            sst += (yt - y_mean) ** 2
            diff = max(-15.0, min(15.0, 2.0 * (yt - yp)))
            qlike += math.exp(diff) - diff - 1.0
        fold_metrics.append({
            "test_rmse": math.sqrt(sse / n_ev),
            "test_r2": 1.0 - sse / sst if sst > 1e-12 else 0.0,
            "test_qlike": qlike / n_ev,
        })
    return fold_metrics


def eval_persistence(y_arr, d_out, folds, mode="zero", aux_arr=None, d_aux=0):
    """Naive baseline: 'zero' (predict 0), 'train_mean', or 'lag_vol' (predict aux[1] = trailing 12-bar log-RV)."""
    out = []
    for (tb, te, vb, ve, sb, se) in folds:
        n_tr = te - tb
        n_ev = se - sb
        means = [0.0] * d_out
        if mode == "train_mean":
            for r in range(tb, te):
                yb = r * d_out
                for k in range(d_out):
                    means[k] += y_arr[yb + k] / n_tr
        y_mean = [0.0] * d_out
        for r in range(sb, se):
            yb = r * d_out
            for k in range(d_out):
                y_mean[k] += y_arr[yb + k] / n_ev
        sse = 0.0
        sst = 0.0
        qlike = 0.0
        for r in range(sb, se):
            yb = r * d_out
            for k in range(d_out):
                yt = y_arr[yb + k]
                if mode == "zero":
                    yp = 0.0
                elif mode == "train_mean":
                    yp = means[k]
                elif mode == "lag_vol":
                    yp = aux_arr[r * d_aux + (1 if d_aux == 3 else k)]
                else:
                    yp = 0.0
                sse += (yp - yt) ** 2
                sst += (yt - y_mean[k]) ** 2
                if mode == "lag_vol":
                    diff = max(-15.0, min(15.0, 2.0 * (yt - yp)))
                    qlike += math.exp(diff) - diff - 1.0
        rec = {
            "test_rmse": math.sqrt(sse / (n_ev * d_out)),
            "test_r2": 1.0 - sse / sst if sst > 1e-12 else 0.0,
        }
        if mode == "lag_vol":
            rec["test_qlike"] = qlike / (n_ev * d_out)
        out.append(rec)
    return out


def mean_key(lst, key):
    return sum(d[key] for d in lst) / len(lst)


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def build_vol_dataset(sessions_5m, out_path, lookback=12, horizon=12):
    """F1/F2: L=12 5m OHLC quats -> next-12-bar log realized volatility + HAR-RV 3 lags in aux."""
    x_arr = array.array("f")
    y_arr = array.array("f")
    aux_arr = array.array("f")
    ts_arr = array.array("q")

    # Keep rolling squared 5m returns across sessions for 78-bar (1-day) HAR-RV lag
    hist_r2 = []

    for sess in sessions_5m:
        m = len(sess)
        if m < lookback + horizon + 2:
            for i in range(1, m):
                r = math.log(sess[i][4] / sess[i - 1][4])
                hist_r2.append(r * r)
            continue
        # Precompute bar quats and squared returns for this session (index 1..m-1)
        quats = [None] * m
        r2 = [0.0] * m
        for i in range(1, m):
            quats[i] = bar_quat(sess[i - 1][4], sess[i])
            r2[i] = quats[i][0] * quats[i][0]

        for t in range(1, m):
            hist_r2.append(r2[t])
            if t < lookback or (t + horizon) >= m:
                continue
            # Require at least 78 historical bars for HAR-RV long lag
            if len(hist_r2) < 78:
                continue
            # Input: lookback quats [t - lookback + 1 .. t]
            for s in range(t - lookback + 1, t + 1):
                q = quats[s]
                x_arr.append(q[0])
                x_arr.append(q[1])
                x_arr.append(q[2])
                x_arr.append(q[3])
            # Target: log RV over [t+1 .. t+horizon]
            fut_rv = sum(r2[t + 1: t + horizon + 1]) + EPS_VOL
            y_arr.append(0.5 * math.log(fut_rv))

            # HAR-RV lags: 1-bar, 12-bar, 78-bar (scaled to 12-bar equivalent log-RV)
            rv1 = 12.0 * r2[t] + EPS_VOL
            rv12 = sum(r2[t - 11: t + 1]) + EPS_VOL
            rv78 = (12.0 / 78.0) * sum(hist_r2[-78:]) + EPS_VOL
            aux_arr.append(0.5 * math.log(rv1))
            aux_arr.append(0.5 * math.log(rv12))
            aux_arr.append(0.5 * math.log(rv78))
            ts_arr.append(sess[t][0])

    n_rows = len(ts_arr)
    purge = max(horizon, 12)
    folds = make_walk_forward_folds(n_rows, purge)
    write_qfin(out_path, lookback * 4, 1, 3, purge, folds, x_arr, y_arr, aux_arr, ts_arr)

    ridge = fit_eval_ridge(x_arr, y_arr, lookback * 4, 1, folds)
    for fi, f in enumerate(folds):
        ridge[fi]["test_qlike"] = eval_vol_extra(y_arr, f[4], f[5], ridge[fi]["test_preds"])
        del ridge[fi]["test_preds"]
    har = eval_har_rv(aux_arr, y_arr, folds)
    pers = eval_persistence(y_arr, 1, folds, mode="lag_vol", aux_arr=aux_arr, d_aux=3)

    return {
        "file": os.path.basename(out_path),
        "n_rows": n_rows,
        "d_in": lookback * 4,
        "d_out": 1,
        "d_aux": 3,
        "lookback": lookback,
        "horizon": horizon,
        "purge_gap": purge,
        "folds": folds,
        "baselines": {
            "persistence_lag12": {
                "rmse_mean": mean_key(pers, "test_rmse"),
                "r2_mean": mean_key(pers, "test_r2"),
                "qlike_mean": mean_key(pers, "test_qlike"),
                "per_fold": pers,
            },
            "har_rv": {
                "rmse_mean": mean_key(har, "test_rmse"),
                "r2_mean": mean_key(har, "test_r2"),
                "qlike_mean": mean_key(har, "test_qlike"),
                "per_fold": har,
            },
            "ridge": {
                "rmse_mean": mean_key(ridge, "test_rmse"),
                "r2_mean": mean_key(ridge, "test_r2"),
                "qlike_mean": mean_key(ridge, "test_qlike"),
                "per_fold": ridge,
            },
        },
    }


def build_ohlc4_dataset(sessions, out_path, lookback=8, purge=12, max_ridge_train=None):
    """F3/F4/F7: L=8 OHLC quats -> next-bar stationary (r_c, r_o, r_h, r_l)."""
    x_arr = array.array("f")
    y_arr = array.array("f")
    aux_arr = array.array("f")
    ts_arr = array.array("q")

    for sess in sessions:
        m = len(sess)
        if m < lookback + 3:
            continue
        quats = [None] * m
        for i in range(1, m):
            quats[i] = bar_quat(sess[i - 1][4], sess[i])
        for t in range(lookback, m - 1):
            for s in range(t - lookback + 1, t + 1):
                q = quats[s]
                x_arr.append(q[0])
                x_arr.append(q[1])
                x_arr.append(q[2])
                x_arr.append(q[3])
            qt1 = quats[t + 1]
            y_arr.append(qt1[0])
            y_arr.append(qt1[1])
            y_arr.append(qt1[2])
            y_arr.append(qt1[3])
            ts_arr.append(sess[t][0])

    n_rows = len(ts_arr)
    folds = make_walk_forward_folds(n_rows, purge)
    write_qfin(out_path, lookback * 4, 4, 0, purge, folds, x_arr, y_arr, aux_arr, ts_arr)

    ridge = fit_eval_ridge(x_arr, y_arr, lookback * 4, 4, folds, max_train_rows=max_ridge_train)
    for fi in range(len(folds)):
        ridge[fi]["valid_bar_pct"] = eval_ohlc4_validity(ridge[fi]["test_preds"])
        del ridge[fi]["test_preds"]
    mean_base = eval_persistence(y_arr, 4, folds, mode="train_mean")
    zero_base = eval_persistence(y_arr, 4, folds, mode="zero")

    return {
        "file": os.path.basename(out_path),
        "n_rows": n_rows,
        "d_in": lookback * 4,
        "d_out": 4,
        "d_aux": 0,
        "lookback": lookback,
        "horizon": 1,
        "purge_gap": purge,
        "folds": folds,
        "baselines": {
            "zero": {
                "rmse_mean": mean_key(zero_base, "test_rmse"),
                "r2_mean": mean_key(zero_base, "test_r2"),
                "per_fold": zero_base,
            },
            "train_mean": {
                "rmse_mean": mean_key(mean_base, "test_rmse"),
                "r2_mean": mean_key(mean_base, "test_r2"),
                "per_fold": mean_base,
            },
            "ridge": {
                "rmse_mean": mean_key(ridge, "test_rmse"),
                "r2_mean": mean_key(ridge, "test_r2"),
                "valid_bar_pct_mean": mean_key(ridge, "valid_bar_pct"),
                "per_fold": ridge,
            },
        },
    }


def build_aligned_5m_sessions(sym_5m_sessions_map, syms):
    """Intersect exact 5m timestamps across all 4 symbols and split into contiguous sessions."""
    maps = []
    for s in syms:
        d = {}
        for sess in sym_5m_sessions_map[s]:
            for b in sess:
                d[b[0]] = b
        maps.append(d)
    common_ts = sorted(set(maps[0].keys()).intersection(*(m.keys() for m in maps[1:])))
    aligned = [(ts, tuple(m[ts] for m in maps)) for ts in common_ts]
    sessions = []
    cur = []
    prev_ts = None
    for item in aligned:
        ts = item[0]
        if prev_ts is not None and (ts - prev_ts) > SESSION_GAP_5M_MS:
            if cur:
                sessions.append(cur)
            cur = []
        cur.append(item)
        prev_ts = ts
    if cur:
        sessions.append(cur)
    return sessions, len(common_ts)


def build_xasset4_ret_dataset(aligned_sessions, out_path, lookback=8, horizon=6):
    """F5: L=8 synchronized 4-asset 5m return quats -> next-horizon (30m) 4-asset forward returns."""
    x_arr = array.array("f")
    y_arr = array.array("f")
    aux_arr = array.array("f")
    ts_arr = array.array("q")

    for sess in aligned_sessions:
        m = len(sess)
        if m < lookback + horizon + 2:
            continue
        rets = [None] * m
        for i in range(1, m):
            prev_bars = sess[i - 1][1]
            cur_bars = sess[i][1]
            rets[i] = tuple(math.log(cur_bars[k][4] / prev_bars[k][4]) for k in range(4))
        for t in range(lookback, m - horizon):
            for s in range(t - lookback + 1, t + 1):
                r = rets[s]
                for k in range(4):
                    x_arr.append(r[k])
            cur_bars = sess[t][1]
            fut_bars = sess[t + horizon][1]
            for k in range(4):
                y_arr.append(math.log(fut_bars[k][4] / cur_bars[k][4]))
            ts_arr.append(sess[t][0])

    n_rows = len(ts_arr)
    purge = max(horizon, 12)
    folds = make_walk_forward_folds(n_rows, purge)
    write_qfin(out_path, lookback * 4, 4, 0, purge, folds, x_arr, y_arr, aux_arr, ts_arr)

    ridge = fit_eval_ridge(x_arr, y_arr, lookback * 4, 4, folds)
    for fi, f in enumerate(folds):
        ic, dacc = eval_xasset_ic(y_arr, 4, f[4], f[5], ridge[fi]["test_preds"])
        ridge[fi]["mean_ic"] = ic
        ridge[fi]["dir_acc_pct"] = dacc
        del ridge[fi]["test_preds"]
    zero_base = eval_persistence(y_arr, 4, folds, mode="zero")

    return {
        "file": os.path.basename(out_path),
        "n_rows": n_rows,
        "d_in": lookback * 4,
        "d_out": 4,
        "d_aux": 0,
        "lookback": lookback,
        "horizon": horizon,
        "purge_gap": purge,
        "folds": folds,
        "baselines": {
            "zero": {
                "rmse_mean": mean_key(zero_base, "test_rmse"),
                "r2_mean": mean_key(zero_base, "test_r2"),
                "per_fold": zero_base,
            },
            "ridge": {
                "rmse_mean": mean_key(ridge, "test_rmse"),
                "r2_mean": mean_key(ridge, "test_r2"),
                "mean_ic": mean_key(ridge, "mean_ic"),
                "dir_acc_pct_mean": mean_key(ridge, "dir_acc_pct"),
                "per_fold": ridge,
            },
        },
    }


def build_xasset4_vol_dataset(aligned_sessions, out_path, lookback=8, horizon=12):
    """F6: L=8 synchronized 4-asset log-range quats -> next-12-bar (1h) 4-asset log-RV vector."""
    x_arr = array.array("f")
    y_arr = array.array("f")
    aux_arr = array.array("f")
    ts_arr = array.array("q")

    for sess in aligned_sessions:
        m = len(sess)
        if m < lookback + horizon + 2:
            continue
        rngs = [None] * m
        r2 = [None] * m
        for i in range(1, m):
            prev_bars = sess[i - 1][1]
            cur_bars = sess[i][1]
            rngs[i] = tuple(math.log(math.log(cur_bars[k][2] / cur_bars[k][3]) + EPS_RANGE) for k in range(4))
            r2[i] = tuple((math.log(cur_bars[k][4] / prev_bars[k][4])) ** 2 for k in range(4))
        for t in range(max(lookback, 12), m - horizon):
            for s in range(t - lookback + 1, t + 1):
                rg = rngs[s]
                for k in range(4):
                    x_arr.append(rg[k])
            for k in range(4):
                fut_rv = sum(r2[s][k] for s in range(t + 1, t + horizon + 1)) + EPS_VOL
                y_arr.append(0.5 * math.log(fut_rv))
                # Trailing 12-bar log-RV for persistence baseline
                lag_rv = sum(r2[s][k] for s in range(t - 11, t + 1)) + EPS_VOL
                aux_arr.append(0.5 * math.log(lag_rv))
            ts_arr.append(sess[t][0])

    n_rows = len(ts_arr)
    purge = max(horizon, 12)
    folds = make_walk_forward_folds(n_rows, purge)
    write_qfin(out_path, lookback * 4, 4, 4, purge, folds, x_arr, y_arr, aux_arr, ts_arr)

    ridge = fit_eval_ridge(x_arr, y_arr, lookback * 4, 4, folds)
    for fi, f in enumerate(folds):
        n_ev = f[5] - f[4]
        ql = 0.0
        for idx, r in enumerate(range(f[4], f[5])):
            for k in range(4):
                yt = y_arr[r * 4 + k]
                yp = ridge[fi]["test_preds"][idx][k]
                diff = max(-15.0, min(15.0, 2.0 * (yt - yp)))
                ql += math.exp(diff) - diff - 1.0
        ridge[fi]["test_qlike"] = ql / (n_ev * 4)
        del ridge[fi]["test_preds"]
    pers = eval_persistence(y_arr, 4, folds, mode="lag_vol", aux_arr=aux_arr, d_aux=4)

    return {
        "file": os.path.basename(out_path),
        "n_rows": n_rows,
        "d_in": lookback * 4,
        "d_out": 4,
        "d_aux": 4,
        "lookback": lookback,
        "horizon": horizon,
        "purge_gap": purge,
        "folds": folds,
        "baselines": {
            "persistence_lag12": {
                "rmse_mean": mean_key(pers, "test_rmse"),
                "r2_mean": mean_key(pers, "test_r2"),
                "qlike_mean": mean_key(pers, "test_qlike"),
                "per_fold": pers,
            },
            "ridge": {
                "rmse_mean": mean_key(ridge, "test_rmse"),
                "r2_mean": mean_key(ridge, "test_r2"),
                "qlike_mean": mean_key(ridge, "test_qlike"),
                "per_fold": ridge,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Prepare QNN financial evaluation datasets from database/")
    ap.add_argument("--db-root", default="database", help="Root directory containing ardiem symbol folders")
    ap.add_argument("--out-dir", default="artifacts/qnn-datasets/financial", help="Output directory for .bin + manifest")
    args = ap.parse_args()

    t0 = time.monotonic()
    os.makedirs(args.out_dir, exist_ok=True)

    symbols = ["Crypto-BTCUSD", "SPY", "TSLA", "XOM", "VXX"]
    sym_stats = {}
    sess_1m = {}
    sess_5m = {}

    for s in symbols:
        ts_start = time.monotonic()
        bars, st = parse_symbol_1m(os.path.join(args.db_root, s))
        s1 = split_sessions(bars, SESSION_GAP_1M_MS)
        s5, n5 = resample_5m_sessions(s1)
        st["sessions_1m"] = len(s1)
        st["bars_5m"] = n5
        st["sessions_5m"] = len(s5)
        sym_stats[s] = st
        sess_1m[s] = s1
        sess_5m[s] = s5
        print(f"[prep_financial] {s:14s}: 1m={st['unique_bars']:7d} ({len(s1):4d} sess), "
              f"5m={n5:6d} ({len(s5):4d} sess), dups={st['duplicates_dropped']}, "
              f"range={st['start_utc']}..{st['end_utc']} ({time.monotonic()-ts_start:.1f}s)")

    manifest = {
        "schema_version": VERSION,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "db_root": os.path.abspath(args.db_root),
        "symbols": sym_stats,
        "datasets": {},
    }

    print("[prep_financial] Building F1: fin_spy_vol (SPY 5m)...")
    manifest["datasets"]["fin_spy_vol"] = build_vol_dataset(
        sess_5m["SPY"], os.path.join(args.out_dir, "fin_spy_vol.bin"))

    print("[prep_financial] Building F2: fin_btc_vol (Crypto-BTCUSD 5m)...")
    manifest["datasets"]["fin_btc_vol"] = build_vol_dataset(
        sess_5m["Crypto-BTCUSD"], os.path.join(args.out_dir, "fin_btc_vol.bin"))

    print("[prep_financial] Building F3: fin_spy_ohlc4 (SPY 5m)...")
    manifest["datasets"]["fin_spy_ohlc4"] = build_ohlc4_dataset(
        sess_5m["SPY"], os.path.join(args.out_dir, "fin_spy_ohlc4.bin"))

    print("[prep_financial] Building F4: fin_btc_ohlc4 (Crypto-BTCUSD 5m)...")
    manifest["datasets"]["fin_btc_ohlc4"] = build_ohlc4_dataset(
        sess_5m["Crypto-BTCUSD"], os.path.join(args.out_dir, "fin_btc_ohlc4.bin"))

    print("[prep_financial] Building F7: fin_btc_1m (Crypto-BTCUSD 1m full scale)...")
    manifest["datasets"]["fin_btc_1m"] = build_ohlc4_dataset(
        sess_1m["Crypto-BTCUSD"], os.path.join(args.out_dir, "fin_btc_1m.bin"),
        lookback=8, purge=30, max_ridge_train=100000)

    print("[prep_financial] Aligning 4-asset 5m cross-section (SPY, TSLA, XOM, VXX)...")
    x_syms = ["SPY", "TSLA", "XOM", "VXX"]
    aligned_5m, n_aligned = build_aligned_5m_sessions(sess_5m, x_syms)
    manifest["xasset4_aligned_5m_bars"] = n_aligned
    manifest["xasset4_aligned_5m_sessions"] = len(aligned_5m)
    print(f"[prep_financial] Aligned 4-asset 5m bars: {n_aligned} across {len(aligned_5m)} sessions")

    print("[prep_financial] Building F5: fin_xasset4_ret (4-asset 5m -> 30m returns)...")
    manifest["datasets"]["fin_xasset4_ret"] = build_xasset4_ret_dataset(
        aligned_5m, os.path.join(args.out_dir, "fin_xasset4_ret.bin"))

    print("[prep_financial] Building F6: fin_xasset4_vol (4-asset 5m -> 1h log-RV)...")
    manifest["datasets"]["fin_xasset4_vol"] = build_xasset4_vol_dataset(
        aligned_5m, os.path.join(args.out_dir, "fin_xasset4_vol.bin"))

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(f"\n[prep_financial] Summary (elapsed {time.monotonic()-t0:.1f}s):")
    for name, info in manifest["datasets"].items():
        b = info["baselines"]
        if "har_rv" in b:
            print(f"  {name:16s}: N={info['n_rows']:7d}, dIn={info['d_in']:2d}, dOut={info['d_out']} | "
                  f"Pers RMSE={b['persistence_lag12']['rmse_mean']:.4f} (R2={b['persistence_lag12']['r2_mean']:.4f}), "
                  f"HAR-RV RMSE={b['har_rv']['rmse_mean']:.4f} (R2={b['har_rv']['r2_mean']:.4f}, QL={b['har_rv']['qlike_mean']:.4f}), "
                  f"Ridge RMSE={b['ridge']['rmse_mean']:.4f} (R2={b['ridge']['r2_mean']:.4f}, QL={b['ridge']['qlike_mean']:.4f})")
        elif "mean_ic" in b.get("ridge", {}):
            print(f"  {name:16s}: N={info['n_rows']:7d}, dIn={info['d_in']:2d}, dOut={info['d_out']} | "
                  f"Zero RMSE={b['zero']['rmse_mean']:.6f}, "
                  f"Ridge RMSE={b['ridge']['rmse_mean']:.6f} (R2={b['ridge']['r2_mean']:.4f}, "
                  f"IC={b['ridge']['mean_ic']:.4f}, Dir={b['ridge']['dir_acc_pct_mean']:.2f}%)")
        elif "persistence_lag12" in b:
            print(f"  {name:16s}: N={info['n_rows']:7d}, dIn={info['d_in']:2d}, dOut={info['d_out']} | "
                  f"Pers RMSE={b['persistence_lag12']['rmse_mean']:.4f} (R2={b['persistence_lag12']['r2_mean']:.4f}, QL={b['persistence_lag12']['qlike_mean']:.4f}), "
                  f"Ridge RMSE={b['ridge']['rmse_mean']:.4f} (R2={b['ridge']['r2_mean']:.4f}, QL={b['ridge']['qlike_mean']:.4f})")
        else:
            print(f"  {name:16s}: N={info['n_rows']:7d}, dIn={info['d_in']:2d}, dOut={info['d_out']} | "
                  f"Mean RMSE={b['train_mean']['rmse_mean']:.6f}, "
                  f"Ridge RMSE={b['ridge']['rmse_mean']:.6f} (R2={b['ridge']['r2_mean']:.4f}, "
                  f"ValidBar={b['ridge']['valid_bar_pct_mean']:.2f}%)")
    print(f"[prep_financial] Wrote {manifest_path}")


if __name__ == "__main__":
    main()
