"""Intervals, paired tests and the decision rule from EVAL_PLAN.md."""

from math import comb, sqrt

import numpy as np

MARGIN = 0.03  # smallest gain worth calling a win
RESAMPLES, SEED = 10_000, 13


def wilson(k, n, z=1.959964):
    """95 percent Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else mid - half), (1.0 if k == n else mid + half)


def mcnemar_exact(only_a, only_b):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)


def holm(pvalues):
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    out, worst = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, pvalues[i] * (len(pvalues) - rank)))
        out[i] = worst
    return out


def bootstrap_means(columns, groups, seed=SEED):
    """Resampled means, one column per system. Problems are drawn within each benchmark, and all
    systems share the same draws, so differences and ratios of columns stay paired."""
    x, groups = np.asarray(columns, dtype=float).T, np.asarray(groups)
    rng = np.random.default_rng(seed)
    parts = [np.flatnonzero(groups == g) for g in sorted(set(groups.tolist()))]
    means = np.empty((RESAMPLES, x.shape[1]))
    for r in range(RESAMPLES):
        means[r] = x[np.concatenate([rng.choice(p, len(p)) for p in parts])].mean(axis=0)
    return means


def verdict(diff, low, high):
    if diff >= MARGIN and low > 0:
        return "win"
    return "loss" if high < 0 else "tie"


def compare(a, b, groups):
    """Paired comparison of two lists of pass or fail, in the same problem order."""
    means = bootstrap_means([a, b], groups)
    low, high = np.percentile(means[:, 0] - means[:, 1], [2.5, 97.5])
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    diff = (sum(a) - sum(b)) / len(a)
    return {
        "n": len(a), "a": int(sum(a)), "b": int(sum(b)),
        "difference": diff, "ci95": [float(low), float(high)],
        "only_a": only_a, "only_b": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b),
        "verdict_for_a": verdict(diff, low, high),
    }  # fmt: skip
