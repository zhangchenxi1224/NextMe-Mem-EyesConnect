"""Replicate the four-endpoint significance and distribution analyses.

Requires NumPy and the private prediction, target and day arrays in docs/mechanisms.md.
Run as python tools/compute_significance.py input.npz new_results_directory.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from compute_mechanisms import B, CONDITIONS, CONTRASTS, MODELS, difference, simultaneous


def statistics(prediction, target, day):
    dates, idx = np.unique(day, return_inverse=True)
    n = len(idx)
    if len(dates) != 89 or n != 1000 or target.shape != (n, 2) or prediction.shape != (n, 3, 5, 2):
        raise ValueError("Unexpected evaluation cohort")
    if not (np.isfinite(prediction).all() and np.isfinite(target).all()):
        raise ValueError("Nonfinite coordinates")
    k = len(dates)
    weights = np.zeros((B, k), dtype=np.int32)
    draws = np.random.default_rng(95).integers(0, k, size=(B, k))
    np.add.at(weights, (np.arange(B)[:, None], draws), 1)
    total = weights @ np.bincount(idx)

    def average(x):
        return np.r_[x.mean(), (weights @ np.bincount(idx, weights=x))/total]

    def quantiles(x):
        # A date selected twice gives each of its samples multiplicity two.
        order = np.argsort(x)
        acc = np.cumsum(weights[:, idx[order]], axis=1, dtype=np.int32)
        ordered = x[order]
        for prob in (.5, .9):
            rank = (total-1) * prob
            low = np.floor(rank).astype(int)
            high = np.ceil(rank).astype(int)
            lower = ordered[(acc <= low[:, None]).sum(axis=1)]
            upper = ordered[(acc <= high[:, None]).sum(axis=1)]
            yield np.r_[np.quantile(x, prob), lower+(upper-lower)*(rank-low)]

    def fmt(x):
        return round(float(x), 10)

    fields = ("pck05", "pck10", "mse", "distance_px", "median_px", "p90_px")
    units = ("pp", "pp", "normalized_squared", "px", "px", "px")
    diag = math.hypot(2880, 2880)
    by_condition = np.empty((B+1, 3, 5, len(fields)))
    errors, levels = {}, []
    for i, m in enumerate(MODELS):
        for j, c in enumerate(CONDITIONS):
            x = prediction[:, i, j]
            d = np.array([math.dist(a, b) / diag for a, b in zip(x, target)])
            mse = (((x - target)/2879)**2).mean(axis=1)
            errors[m,c] = d * diag
            vals = [average(100.0*(d <= .05)), average(100.0*(d <= .10)), average(mse),
                    average(d * diag), *quantiles(d * diag)]
            for k, v in enumerate(vals):
                lo, hi = np.percentile(v[1:], [2.5, 97.5])
                by_condition[:, i, j, k] = v
                levels.append(dict(model=m, condition=c, metric=fields[k], unit="pct" if k<2 else units[k],
                                   estimate=fmt(v[0]), ci95_low=fmt(lo), ci95_high=fmt(hi)))

    def adjust(tests, signals):
        for row, series in zip(tests, signals):
            row["estimate"] = fmt(series[0])
        result = simultaneous(tests, signals, 0)
        for r in result:
            del r["resamples"], r["redraws"]
        return result

    tests, signals, extras, extra_signals = [], [], [], []
    pairs = [(m, "") for m in MODELS] + [("astra", "deepseek"), ("astra", "qwen"), ("qwen", "deepseek")]
    for m, ref in pairs:
        for c in CONTRASTS:
            v = difference(by_condition, m, c)
            if ref:
                v -= difference(by_condition, ref, c)
            for k in range(4):
                tests.append(dict(model=m, reference=ref, contrast=c, metric=fields[k], unit=units[k]))
                signals.append(v[:,k])
            if ref or c == "blur_gain - clear_gain":
                continue
            a, b = c.split(" - ")
            d = errors[m,b] - errors[m,a]
            win = np.where(d>1e-9, 1, np.where(d < -1e-9, -1, 0))
            for k in (4, 5, 6):
                row = dict(model=m, contrast=c, metric=fields[k] if k<6 else "net_win",
                           unit=units[k] if k<6 else "pp", wins="", ties="", losses="")
                if k == 6:
                    row.update(wins=int((win>0).sum()), ties=int((win==0).sum()), losses=int((win<0).sum()))
                extras.append(row)
                extra_signals.append(average(win*100) if k==6 else v[:,k])
    return levels, adjust(tests, signals), adjust(extras, extra_signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with np.load(args.input_npz, allow_pickle=False) as data:
        results = statistics(data["prediction"], data["target"], data["day"])
    paths = ("analysis/condition_intervals.csv", "main/significance.csv", "analysis/error_distribution.csv")
    for file, rows in zip(paths, results):
        path = args.output_dir / file
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

