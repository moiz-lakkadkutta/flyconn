"""Effect sizes, control comparisons and multiple-comparison correction for experiment reports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from scipy import stats as sps


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with pooled s.d. (0 when both groups are constant)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    va = a.var(ddof=1) if na > 1 else 0.0
    vb = b.var(ddof=1) if nb > 1 else 0.0
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    diff = float(a.mean() - b.mean())
    if pooled == 0:
        return 0.0 if diff == 0 else float(np.sign(diff) * np.inf)
    return diff / float(pooled)


def compare_groups(
    test: np.ndarray, control: np.ndarray, *, seed: int = 0, n_boot: int = 2000
) -> dict[str, float]:
    """Difference of means with a bootstrap 95 % CI, Mann-Whitney p and Cohen's d.

    Infinite ``cohens_d`` (constant groups that differ) is clipped to ±10 so tables stay finite.
    """
    test = np.asarray(test, dtype=float)
    control = np.asarray(control, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        diffs[k] = rng.choice(test, len(test)).mean() - rng.choice(control, len(control)).mean()
    if np.all(test == test[0]) and np.all(control == control[0]):
        p = 1.0 if test[0] == control[0] else 0.0
    else:
        mw = sps.mannwhitneyu(test, control, alternative="two-sided")
        p = float(cast("Any", mw).pvalue)
    d = cohens_d(test, control)
    d = float(np.clip(d, -10, 10)) if np.isfinite(d) else float(np.sign(d) * 10)
    return {
        "mean_test": float(test.mean()),
        "mean_control": float(control.mean()),
        "difference": float(test.mean() - control.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_value": p,
        "cohens_d": d,
        "n_test": len(test),
        "n_control": len(control),
    }


def compare_paired(
    test: np.ndarray, control: np.ndarray, *, seed: int = 0, n_boot: int = 2000
) -> dict[str, float]:
    """Per-trial paired difference: trial k of both conditions shares Poisson seed stream k.

    CI is a bootstrap over trials of the mean per-trial difference; p is Wilcoxon
    signed-rank (1.0 when every difference is zero). ``cohens_d`` keeps the unpaired,
    pooled-s.d. definition of :func:`compare_groups` so effect sizes compare across modes.
    """
    test = np.asarray(test, dtype=float)
    control = np.asarray(control, dtype=float)
    if test.shape != control.shape:
        msg = f"paired comparison needs equal trial counts, got {len(test)} and {len(control)}"
        raise ValueError(msg)
    diff = test - control
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    if not np.any(diff):
        p = 1.0
    else:
        p = float(cast("Any", sps.wilcoxon(diff, alternative="two-sided")).pvalue)
    d = cohens_d(test, control)
    d = float(np.clip(d, -10, 10)) if np.isfinite(d) else float(np.sign(d) * 10)
    return {
        "mean_test": float(test.mean()),
        "mean_control": float(control.mean()),
        "difference": float(diff.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "p_value": p,
        "cohens_d": d,
        "n_test": len(test),
        "n_control": len(control),
    }


def compare_to_nulls(
    test: np.ndarray, nulls: Sequence[np.ndarray], *, seed: int = 0, n_boot: int = 2000
) -> dict[str, float]:
    """One connectome (``test``, per-trial values) against null connectomes (ADR-0013).

    The unit is the connectome: trials on one connectome share its wiring, so each null
    contributes one value, its trial mean. p is the two-sided rank p of the observed mean among
    the null means, ``2 * (1 + #as extreme) / (R + 1)`` capped at 1; it cannot go below
    ``p_floor = 2 / (R + 1)``. The 95 % CI resamples connectomes and then trials (NaN with a
    single null connectome). ``cohens_d`` is NaN: one observed connectome has no spread.
    """
    test = np.asarray(test, dtype=float)
    groups = [np.asarray(g, dtype=float) for g in nulls]
    means = np.array([g.mean() for g in groups])
    r = len(groups)
    observed = float(test.mean())
    tail = 1 + min(int((means >= observed).sum()), int((means <= observed).sum()))
    lo = hi = float("nan")
    if r > 1:
        rng = np.random.default_rng(seed)
        diffs = np.empty(n_boot)
        for k in range(n_boot):
            picked = [groups[i] for i in rng.integers(0, r, r)]
            null_mean = np.mean([rng.choice(g, len(g)).mean() for g in picked])
            diffs[k] = rng.choice(test, len(test)).mean() - null_mean
        lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "mean_test": observed,
        "mean_control": float(means.mean()),
        "difference": observed - float(means.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": min(1.0, 2 * tail / (r + 1)),
        "p_floor": min(1.0, 2 / (r + 1)),
        "cohens_d": float("nan"),
        "n_test": 1,
        "n_control": r,
    }


def bootstrap_mean_ci(
    x: np.ndarray, *, seed: int = 0, n_boot: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of ``x`` (degenerate for constant ``x``)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    tail = (1 - level) / 2 * 100
    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH-adjusted q-values (monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(q_sorted, 1.0)
    return q
