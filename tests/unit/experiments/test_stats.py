"""Tests for effect sizes and control comparisons used in experiment reports."""

import numpy as np
import pytest

from flyconn.experiments.stats import (
    benjamini_hochberg,
    bootstrap_mean_ci,
    cohens_d,
    compare_groups,
    compare_to_nulls,
)


def test_cohens_d_and_sign():
    a = np.array([10.0, 12.0, 11.0, 13.0])
    b = np.array([5.0, 6.0, 5.5, 6.5])
    d = cohens_d(a, b)
    assert d > 3
    assert cohens_d(b, a) == -d
    assert cohens_d(a, a) == 0.0


def test_compare_groups_reports_difference_ci_and_pvalue():
    rng = np.random.default_rng(0)
    test = rng.normal(20, 2, size=30)
    ctrl = rng.normal(10, 2, size=30)
    r = compare_groups(test, ctrl, seed=0)
    assert r["mean_test"] > r["mean_control"]
    assert r["difference"] > 8
    assert r["ci_low"] < r["difference"] < r["ci_high"]
    assert r["p_value"] < 0.001
    assert r["cohens_d"] > 3
    assert r["n_test"] == 30 and r["n_control"] == 30


def test_compare_groups_handles_all_zero_control():
    r = compare_groups(np.array([1.0, 2.0, 3.0]), np.zeros(5), seed=0)
    assert r["difference"] == 2.0
    assert np.isfinite(r["cohens_d"])


def test_benjamini_hochberg_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.02, 0.3, 0.9])
    q = benjamini_hochberg(p)
    assert (q >= p).all() and (q <= 1).all()
    assert (np.diff(q[np.argsort(p)]) >= 0).all()
    np.testing.assert_allclose(q, [0.005, 0.025, 0.03333333, 0.375, 0.9], rtol=1e-6)


def test_bootstrap_mean_ci_brackets_mean_and_is_degenerate_for_constants():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 1, size=40)
    lo, hi = bootstrap_mean_ci(x, seed=0)
    assert lo < x.mean() < hi
    assert hi - lo < 1.5
    assert bootstrap_mean_ci(np.full(5, 3.0)) == (3.0, 3.0)


def test_compare_to_nulls_counts_connectomes_not_trials():
    rng = np.random.default_rng(0)
    obs = rng.normal(10, 1, 50)
    nulls = [rng.normal(m, 1, 50) for m in (1.0, 2.0, 3.0, 2.5, 1.5)]
    r = compare_to_nulls(obs, nulls, seed=0)
    assert r["n_test"] == 1 and r["n_control"] == 5
    assert r["p_value"] == pytest.approx(2 / 6)  # two-sided rank p, not ~1e-17
    assert r["p_floor"] == pytest.approx(2 / 6)
    assert r["ci_low"] < r["difference"] < r["ci_high"]
    assert np.isnan(r["cohens_d"])


def test_compare_to_nulls_more_trials_do_not_shrink_p():
    nulls_small = [np.full(5, float(k)) for k in range(4)]
    nulls_big = [np.full(500, float(k)) for k in range(4)]
    p_small = compare_to_nulls(np.full(5, 9.0), nulls_small)["p_value"]
    p_big = compare_to_nulls(np.full(500, 9.0), nulls_big)["p_value"]
    assert p_small == p_big == pytest.approx(2 / 5)


def test_compare_to_nulls_can_reach_significance_with_enough_connectomes():
    nulls = [np.full(3, k / 100) for k in range(99)]
    assert compare_to_nulls(np.full(3, 5.0), nulls)["p_value"] == pytest.approx(0.02)
    # tied everywhere (silent readout under every connectome): no evidence
    assert compare_to_nulls(np.zeros(3), [np.zeros(3)] * 9)["p_value"] == 1.0


def test_compare_to_nulls_single_connectome_has_no_ci():
    r = compare_to_nulls(np.ones(4), [np.zeros(4)])
    assert r["p_value"] == 1.0 and np.isnan(r["ci_low"]) and np.isnan(r["ci_high"])
