"""Paired block/session bootstrap; never treat ticks or words as independent runs."""

import math
import random
import numpy as np

SEED = 20261227
DRAWS = 10000
QUANTILES = (50, 95, 99)


def balance(arms, count, seed=SEED):
    """Williams rows as in bench.live_matrix.balance. Exact cycles balance carry-over."""
    if not arms or count < 1 or len(set(arms)) != len(arms):
        raise ValueError("need unique arms and positive block count")
    n = len(arms)
    pattern = [0] + [(i + 1) // 2 if i % 2 else n - i // 2 for i in range(1, n)]
    rng = random.Random(seed)
    result = []
    while len(result) < count:
        order = list(arms)
        rng.shuffle(order)
        rows = [[order[(i + j) % n] for i in pattern] for j in range(n)]
        if n % 2:
            rows += [row[::-1] for row in rows]
        rng.shuffle(rows)
        result.extend(rows)
    return result[:count]


def describe(samples):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("invalid samples")
    if not x.size:
        return None
    x.sort()
    return dict(
        n=int(x.size),
        mean=float(x.mean()),
        max=float(x[-1]),
        **{f"p{p}": float(x[math.ceil(p * len(x) / 100) - 1]) for p in QUANTILES},
    )


def _bootstrap_quantiles(groups, weights, percentile):
    # Inverse empirical CDF of the concatenated blocks with multiplicity. Binary
    # search all bootstrap ranks at once, without allocating draws x total_ticks.
    arrays = [np.sort(np.asarray(a, dtype=np.float64)) for a in groups]
    if not arrays or any(not a.size or a.ndim != 1 or not np.isfinite(a).all() for a in arrays):
        raise ValueError("incomplete or nonfinite block")
    merged = np.sort(np.concatenate(arrays))
    need = ((weights @ np.array([len(a) for a in arrays])) * percentile + 99) // 100
    lo = np.full(len(weights), -1, dtype=np.int64)
    hi = np.full(len(weights), len(merged) - 1, dtype=np.int64)
    for _ in range(len(merged).bit_length()):
        mid = (hi + lo) // 2
        test = merged[mid.clip(min=0)]
        rank = sum(w * np.searchsorted(a, test, "right") for w, a in zip(weights.T, arrays))
        hi = np.where(rank >= need, mid.clip(min=0), hi)
        lo = np.where(rank < need, mid, lo)
    return merged[hi]


def paired(arms, controls, candidate, percentile=50, *, draws=DRAWS, seed=SEED):
    """Compare candidate with fastest matched control, reselecting on every draw."""
    if (
        not controls
        or candidate in controls
        or len(set(controls)) != len(controls)
        or not 1 <= percentile <= 100
        or draws < 100
    ):
        raise ValueError("invalid comparison")
    labels = [*controls, candidate]
    n = len(arms[candidate])
    if not n or any(len(arms[a]) != n for a in labels):
        raise ValueError("expected the same paired blocks")
    if n == 1:
        draws = 0  # a single soak does not provide a replicated session interval
    rng = np.random.default_rng(seed)
    weights = np.vstack((np.ones((1, n), dtype=np.int64), rng.multinomial(n, [1 / n] * n, size=draws)))
    stats = [_bootstrap_quantiles(arms[k], weights, percentile) for k in labels]
    idx = np.argmin([s[0] for s in stats[:-1]])
    baseline = np.minimum.reduce(stats[:-1])
    test = stats[-1]
    if (baseline <= 0).any() or (test <= 0).any():
        raise ValueError("ratios require positive quantiles")
    reduction = 1 - test / baseline
    saving = baseline - test

    def interval(values):
        if not draws:
            return None
        values = np.sort(values[1:])
        return [float(values[math.ceil(q * draws) - 1]) for q in (0.025, 0.975)]

    return dict(
        units=n,
        seed=seed,
        draws=draws,
        percentile=percentile,
        controls=list(controls),
        fastest=controls[int(idx)],
        candidate=candidate,
        baseline_ms=float(baseline[0]),
        candidate_ms=float(test[0]),
        saving_ms=float(saving[0]),
        reduction=float(reduction[0]),
        speedup=float(baseline[0] / test[0]),
        paired_95=dict(reduction=interval(reduction), saving_ms=interval(saving)),
    )
