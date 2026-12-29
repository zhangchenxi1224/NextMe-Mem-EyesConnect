"""Aggregate paired gaze probes, using a private NPZ supplied by the researcher.

See docs/mechanisms.md for the array schema, units and interpretation. No model calls.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

MODELS = ("deepseek", "astra", "qwen")
CONDITIONS = ("target", "recent_clear", "recent_blur", "related_clear", "related_blur")
CONTRASTS = (
    "recent_clear - target", "recent_blur - target", "recent_blur - recent_clear",
    "related_clear - recent_clear", "related_blur - recent_blur", "related_blur - related_clear",
    "related_clear - target", "related_blur - target", "blur_gain - clear_gain",
)
FIELDS = ("pck05", "pck10", "mse", "distance_px", "last_px", "recent_px", "memory_px")
B = 5000


def weight_matrix(day, task):
    """Rows 0 and 1..B are original frequencies and day-cluster resamples."""
    rng = np.random.default_rng(95)
    d = int(day.max()) + 1
    counts = np.array([np.bincount(day[task == t], minlength=d) for t in np.unique(task)])
    if np.any((counts > 0).sum(axis=1) < 2):
        raise ValueError("A task has no other-day candidates")
    kept, rejected, remaining = [], 0, B
    while remaining:
        draws = rng.integers(0, d, size=(remaining, d))
        w = np.zeros((remaining, d), dtype=int)
        np.add.at(w, (np.arange(remaining)[:, None], draws), 1)
        # No query may be paired with its own day. Redraw a whole replicate
        # if a task with positive weight occurs on just one distinct date.
        good = np.all(((w > 0).astype(int) @ (counts > 0).T) != 1, axis=1)
        kept.append(w[good])
        remaining -= int(good.sum())
        rejected += int((~good).sum())
        if rejected > B * 10:
            raise ValueError("Too few eligible date resamples")
    return np.vstack([np.ones(d), *kept]), rejected


def score_block(pred, truth, recent, memory):
    """Output [query i, prediction j, metric k]. Same index means a true pair."""
    def distances(coords):
        return np.hypot(coords[:, None, 0] - pred[None, :, 0],
                        coords[:, None, 1] - pred[None, :, 1])

    def mean_distance(coords):
        ds = [distances(coords[:, k]) for k in range(coords.shape[1])]
        return np.nanmean(ds, axis=0)

    d = distances(truth)
    diag = np.hypot(2880, 2880)
    return np.stack([100.0 * (d <= .05 * diag), 100.0 * (d <= .10 * diag),
                     (d / 2879)**2 / 2, d, distances(recent[:, -1]),
                     mean_distance(recent), mean_distance(memory)], axis=-1)


def levels(prediction, target, recent, memory, task, day, weights):
    """Recompute the comparison pool for each bootstrap draw, including donor weights."""
    num = np.zeros((len(weights), 3, 5, len(FIELDS), 2))
    total = weights @ np.bincount(day, minlength=weights.shape[1])
    for t in np.unique(task):
        ix = np.flatnonzero(task == t)
        dates, local = np.unique(day[ix], return_inverse=True)
        indicators = np.eye(len(dates))[local]
        w = weights[:, dates]
        in_day = w * indicators.sum(axis=0)
        denominator = in_day.sum(axis=1, keepdims=True) - in_day
        if np.any((denominator == 0) & (w > 0)):
            raise ValueError("Empty donor set")
        multiplier = w / np.maximum(denominator, 1)
        for m in range(len(MODELS)):
            for c in range(len(CONDITIONS)):
                z = score_block(prediction[ix, m, c], target[ix], recent[ix], memory[ix])
                diag = z[np.arange(len(ix)), np.arange(len(ix))]
                num[:, m, c, :, 0] += w @ (indicators.T @ diag)
                # S[a,b,k] sums pair scores for query day a and donor day b.
                grouped = np.stack([indicators.T @ v @ indicators for v in z.transpose(2, 0, 1)], axis=-1)
                grouped[np.arange(len(dates)), np.arange(len(dates))] = 0
                by_day = (w @ grouped.transpose(1, 0, 2).reshape(len(dates), -1)).reshape(
                    len(w), len(dates), len(FIELDS))
                paired = np.einsum("ba,bak->bk", multiplier, by_day)
                num[:, m, c, :, 1] += paired
                # Independent direct sum over eligible pairs, for original and two draws.
                for b in ({0, 1, len(w)-1} if len(w) > 1 else {0}):
                    query = w[b, local]
                    donor = (local[:, None] != local[None, :]) * query[None, :]
                    probs = donor / np.maximum(donor.sum(axis=1, keepdims=True), 1)
                    direct = np.einsum("i,ij,ijk->k", query, probs, z)
                    np.testing.assert_allclose(paired[b], direct, rtol=1e-9, atol=1e-7)
    return num / total[:, None, None, None, None]


def difference(values, model, contrast):
    def at(name):
        return values[:, MODELS.index(model), CONDITIONS.index(name)]
    if contrast == "blur_gain - clear_gain":
        return (at("related_blur") - at("recent_blur")) - (at("related_clear") - at("recent_clear"))
    a, b = contrast.split(" - ")
    return at(a) - at(b)


def make_rows(values, n, subset, rejected):
    def fmt(x):
        return round(float(x), 10)
    def components(x):
        return dict(observed=fmt(x[0]),mismatched=fmt(x[1]),excess=fmt(x[0]-x[1]))
    levels_table, tests, signals = [], [], []
    for i, m in enumerate(MODELS):
        for j, mode in enumerate(CONDITIONS):
            for k, metric in enumerate(FIELDS):
                levels_table.append(dict(model=m, condition=mode, metric=metric, n=n,
                                         **components(values[0, i, j, k])))
    pairs = [(m, "") for m in MODELS] + [("astra", "deepseek"), ("astra", "qwen"), ("qwen", "deepseek")]
    for model, ref in pairs:
        for contrast in CONTRASTS:
            dx = difference(values, model, contrast)
            sub = difference(subset, model, contrast)
            if ref:
                dx = dx - difference(values, ref, contrast)
                sub = sub - difference(subset, ref, contrast)
            for k, metric in enumerate(FIELDS):
                tests.append(dict(model=model, reference=ref, contrast=contrast, metric=metric,
                                  unit=("pp" if k < 2 else "normalized_squared" if k == 2 else "px"),
                                  **components(dx[0, k]), excess_987=fmt(sub[0, k, 0]-sub[0, k, 1])))
                signals.append(dx[:, k, 0] - dx[:, k, 1])
    return levels_table, simultaneous(tests, signals, rejected)


def simultaneous(tests, signals, rejected):
    def fmt(x):
        return round(float(x), 10)
    draws = np.array(signals)
    obs, boot = draws[:, 0], draws[:, 1:]
    se = boot.std(axis=1, ddof=1)
    if not np.all(np.isfinite(se) & (se > 0)):
        raise ValueError("Degenerate standard error")
    centered = np.abs(boot - obs[:, None]) / se[:, None]
    maxima = centered.max(axis=0)
    critical = np.percentile(maxima, 95)
    for i, row in enumerate(tests):
        lo, hi = np.percentile(boot[i], [2.5, 97.5])
        stat = abs(obs[i]) / se[i]
        row.update(ci95_low=fmt(lo), ci95_high=fmt(hi), se=fmt(se[i]),
                   p_raw=fmt((1 + (centered[i] >= stat).sum())/(B+1)),
                   p_adj=fmt((1 + (maxima >= stat).sum())/(B+1)),
                   sim95_low=fmt(obs[i]-critical*se[i]), sim95_high=fmt(obs[i]+critical*se[i]),
                   family_size=len(tests), resamples=B, redraws=rejected)
    return tests


def radial_probe(prediction, target, day, weights):
    """Match a change in typical radius without using labels or changing direction."""
    center = 1439.5
    diag = np.hypot(2880, 2880)
    fields = FIELDS[:4] + ("radius_px", "central_pct")
    tests, signals = [], []

    def score(x):
        delta = x - target
        d2 = (delta**2).sum(axis=-1)
        return np.stack([100.0*(d2 <= (.05*diag)**2), 100.0*(d2 <= (.1*diag)**2),
                         d2/(2*2879**2), np.sqrt(d2)], axis=-1)

    def center_rate(x):
        return 100 * np.all((x >= 960) & (x < 1920), axis=-1)

    def summarize(x):
        grouped = np.stack([np.bincount(day, weights=v) for v in x.T], axis=-1)
        return (weights @ grouped) / denominator[:, None]

    denominator = weights @ np.bincount(day)
    for m, model in enumerate(MODELS):
        for j in [2, 3, 4, 5]:
            contrast = CONTRASTS[j]
            later, earlier = contrast.split(" - ")
            a = prediction[:, m, CONDITIONS.index(earlier)]
            b = prediction[:, m, CONDITIONS.index(later)]
            radii_a = np.linalg.norm(a-center, axis=1)
            radii_b = np.linalg.norm(b-center, axis=1)
            sums_a = np.bincount(day, weights=radii_a) * weights
            sums_b = np.bincount(day, weights=radii_b) * weights
            # Each query uses only predictions on all other sampled dates.
            factors = (sums_b.sum(axis=1, keepdims=True)-sums_b) / (sums_a.sum(axis=1, keepdims=True)-sums_a)
            if not np.all(np.isfinite(factors)):
                raise ValueError("Not enough other-day predictions for calibration")
            before = summarize(np.column_stack([score(a), radii_a, center_rate(a)]))
            after = summarize(np.column_stack([score(b), radii_b, center_rate(b)]))
            scaled = np.empty((len(weights), 4))
            for pos in range(0, len(weights), 128):
                batch = slice(pos, pos+128)
                pseudo = np.clip(center + factors[batch][:, day, None]*(a-center), 0, 2879)
                scaled[batch] = np.einsum("bn,bnk->bk", weights[batch][:, day], score(pseudo))/denominator[batch, None]
            for k, metric in enumerate(fields):
                # Radius and central proportion describe the raw prediction shift.
                ref = scaled[:, k] if k < 4 else before[:, k]
                tests.append(dict(model=model, contrast=contrast, metric=metric,
                                  unit="pp" if k in (0, 1, 5) else "normalized_squared" if k == 2 else "px",
                                  before=round(before[0,k],10), after=round(after[0,k],10),
                                  scaled=round(scaled[0,k],10) if k < 4 else "",
                                  estimate=round(after[0,k]-ref[0],10),
                                  scale_min=round(factors[0].min(),8), scale_max=round(factors[0].max(),8)))
                signals.append(after[:, k]-ref)
    return simultaneous(tests, signals, 0)


def analyze(prediction, target, recent, memory, task, day, keep):
    n = len(day)
    if (n != 1000 or prediction.shape != (n,3,5,2) or target.shape != (n,2)
            or recent.shape != (n,8,2) or memory.shape != (n,21,2)
            or day.shape != (n,) or task.shape != (n,) or keep.shape != (n,)
            or keep.dtype != np.bool_ or keep.sum() != 987):
        raise ValueError("Expected the frozen benchmark layout")
    if not all(np.isfinite(a).all() for a in (prediction, target, recent[:, -1], memory)):
        raise ValueError("Nonfinite coordinates")
    valid = np.isfinite(recent).all(axis=-1)
    if not (np.array_equal(~valid, np.isnan(recent).all(axis=-1))
            and np.all(valid.sum(axis=1) >= 6) and np.all(valid[:, 1:] >= valid[:, :-1])):
        raise ValueError("Left-pad the recent frames with NaN")
    _, ix = np.unique(day, return_inverse=True)
    weights, rejected = weight_matrix(ix, task)
    main = levels(prediction, target, recent, memory, task, ix, weights)
    subset = levels(prediction[keep], target[keep], recent[keep], memory[keep],
                    task[keep], ix[keep], weights[:1])
    base = np.random.default_rng(95).integers(0, len(weights[0]), size=(B, len(weights[0])))
    original = np.zeros_like(weights)
    original[0] = 1
    np.add.at(original[1:], (np.arange(B)[:, None], base), 1)
    return (*make_rows(main, n, subset, rejected), radial_probe(prediction, target, ix, original))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with np.load(args.input_npz, allow_pickle=False) as data:
        results = analyze(**{k: data[k] for k in ("prediction","target","recent","memory","task","day","keep")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for f, table in zip(("mechanism_levels.csv", "mechanism_tests.csv", "radial_tests.csv"), results):
        with (args.output_dir/f).open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)

