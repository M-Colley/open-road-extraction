import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from orx.stats import (
    block_ci,
    block_means,
    block_ratio_ci,
    contrast,
    holm,
    paired_test,
    rank_biserial,
    run_test,
)


def test_rank_biserial_extremes():
    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([-1.0, -2.0, -3.0])) == -1.0


def test_rank_biserial_symmetric_is_zero():
    assert rank_biserial(np.array([1.0, -1.0, 2.0, -2.0])) == pytest.approx(0.0)


def test_rank_biserial_ignores_zero_and_nan():
    assert rank_biserial(np.array([0.0, np.nan, 1.0, 2.0])) == 1.0
    assert np.isnan(rank_biserial(np.array([0.0, 0.0, np.nan])))


def test_rank_biserial_hand_value():
    # ranks of |d| are 1, 2, 3; positive ranks sum to 4, negative to 2; (4 - 2) / 6
    assert rank_biserial(np.array([1.0, -2.0, 3.0])) == pytest.approx(1 / 3)


def test_paired_test_drops_non_finite_pairs():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.5, 1, 20), rng.normal(0, 1, 20)
    a[3], b[5] = np.nan, np.inf
    out = paired_test(a, b)
    d = np.delete(a - b, [3, 5])
    assert out["n_pairs"] == 18
    assert out["p"] == pytest.approx(sps.wilcoxon(d).pvalue)
    assert out["w"] == pytest.approx(sps.wilcoxon(d).statistic)
    assert out["mean_diff"] == pytest.approx(d.mean())
    assert out["median_diff"] == pytest.approx(np.median(d))
    assert out["r_rb"] == pytest.approx(rank_biserial(d))


def test_paired_test_identical_and_empty():
    x = np.array([1.0, 2.0, 3.0])
    out = paired_test(x, x)
    assert out["n_pairs"] == 3
    assert np.isnan(out["p"]) and np.isnan(out["w"])
    empty = paired_test(np.array([np.nan]), np.array([1.0]))
    assert empty["n_pairs"] == 0
    assert np.isnan(empty["mean_diff"])


def test_block_means():
    values = np.array([1.0, 2.0, 3.0, np.nan, np.nan])
    blocks = np.array(["a", "a", "b", "b", "c"])
    assert block_means(values, blocks).tolist() == [1.5, 3.0]


def test_block_ci_needs_two_blocks():
    lo, hi = block_ci(np.array([1.0, 2.0]), np.array(["a", "a"]))
    assert np.isnan(lo) and np.isnan(hi)
    lo, hi = block_ci(np.array([1.0, 1.0]), np.array(["a", "b"]))
    assert np.isnan(lo) and np.isnan(hi)


def test_block_ci_contains_mean():
    rng = np.random.default_rng(1)
    blocks = np.repeat(np.arange(12), 5)
    values = rng.normal(0.3, 0.2, blocks.size) + 0.1 * blocks
    lo, hi = block_ci(values, blocks, n_resamples=2000)
    mean = block_means(values, blocks).mean()
    assert lo <= mean <= hi
    assert block_ci(values, blocks, n_resamples=2000) == (lo, hi)


def test_block_ci_targets_the_mean_over_values_with_unequal_blocks():
    # Four blocks of 10 values near 0.8 and eight single values near 0.2. The mean over values
    # is 0.7, and the mean of the block means is 0.4.
    rng = np.random.default_rng(2)
    blocks = np.concatenate([np.repeat(np.arange(4), 10), np.arange(4, 12)])
    values = np.where(blocks < 4, 0.8, 0.2) + rng.normal(0, 0.01, blocks.size)
    values[0] = np.nan  # ignored
    lo, hi = block_ci(values, blocks, n_resamples=2000)
    assert lo <= np.nanmean(values) <= hi
    assert lo > block_means(values, blocks).mean()


def test_holm_matches_statsmodels_and_keeps_nan():
    p = np.array([0.01, 0.04, np.nan, 0.03, 0.2])
    out = holm(p)
    ok = ~np.isnan(p)
    np.testing.assert_allclose(out[ok], multipletests(p[ok], method="holm")[1])
    assert np.isnan(out[2])
    assert np.isnan(holm(np.array([np.nan, np.nan]))).all()


def test_block_ratio_ci_brackets_ratio_of_sums():
    rng = np.random.default_rng(0)
    den = rng.uniform(5, 15, 30)
    num = den * rng.uniform(0.3, 0.7, 30)
    sums = pd.DataFrame({"n": num, "d": den})
    lo, hi = block_ratio_ci(sums, "n", "d", n_resamples=500)
    assert lo < num.sum() / den.sum() < hi
    assert block_ratio_ci(sums, "n", "d", n_resamples=500) == (lo, hi)


def test_block_ratio_ci_paired_difference():
    rng = np.random.default_rng(1)
    d1, d2 = rng.uniform(5, 15, 30), rng.uniform(5, 15, 30)
    n1, n2 = d1 * rng.uniform(0.5, 0.8, 30), d2 * rng.uniform(0.3, 0.6, 30)
    sums = pd.DataFrame({"n1": n1, "d1": d1, "n2": n2, "d2": d2})
    lo, hi = block_ratio_ci(sums, "n1", "d1", ("n2", "d2"), n_resamples=500)
    diff = n1.sum() / d1.sum() - n2.sum() / d2.sum()
    assert lo < diff < hi
    assert lo > 0


def test_block_ratio_ci_single_block_is_nan():
    lo, hi = block_ratio_ci(pd.DataFrame({"n": [1.0], "d": [2.0]}), "n", "d")
    assert np.isnan(lo) and np.isnan(hi)


def test_run_test_welch_matches_scipy_and_hand_values():
    a, b = [0.30, 0.33, 0.34], [0.29, 0.30, 0.31]
    res = run_test(a, b)
    ref = sps.ttest_ind(a, b, equal_var=False)
    assert res["t"] == pytest.approx(ref.statistic)
    assert res["p"] == pytest.approx(ref.pvalue)
    va, vb = np.var(a, ddof=1) / 3, np.var(b, ddof=1) / 3
    df = (va + vb) ** 2 / (va**2 / 2 + vb**2 / 2)
    assert res["df"] == pytest.approx(df)
    half = sps.t.ppf(0.975, df) * np.sqrt(va + vb)
    assert res["mean_diff"] == pytest.approx(np.mean(a) - np.mean(b))
    assert res["ci_low"] == pytest.approx(res["mean_diff"] - half)
    assert res["ci_high"] == pytest.approx(res["mean_diff"] + half)
    assert res["sd_a"] == pytest.approx(np.std(a, ddof=1))
    assert (res["n_runs_a"], res["n_runs_b"]) == (3, 3)


def test_run_test_paired_drops_incomplete_pairs():
    res = run_test([0.5, 0.6, np.nan, 0.7], [0.4, 0.45, 0.3, 0.62], paired=True)
    d = np.array([0.1, 0.15, 0.08])
    assert (res["n_runs_a"], res["n_runs_b"], res["df"]) == (3, 3, 2)
    assert res["mean_diff"] == pytest.approx(d.mean())
    assert res["t"] == pytest.approx(d.mean() / (d.std(ddof=1) / np.sqrt(3)))


def test_run_test_needs_two_runs_and_a_spread():
    one = run_test([0.5], [0.4, 0.45])
    assert one["mean_diff"] == pytest.approx(0.075)
    assert np.isnan(one["p"]) and np.isnan(one["ci_low"]) and np.isnan(one["sd_a"])
    flat = run_test([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert flat["mean_diff"] == 0 and np.isnan(flat["p"]) and np.isnan(flat["t"])


def test_contrast_of_two_groups_equals_welch():
    a, b = [0.30, 0.33, 0.34], [0.29, 0.30, 0.31, 0.35]
    res, ref = contrast([a, b], [1, -1]), run_test(a, b)
    assert res["estimate"] == pytest.approx(ref["mean_diff"])
    for key in ("t", "df", "p", "ci_low", "ci_high"):
        assert res[key] == pytest.approx(ref[key]), key


def test_contrast_t_matches_pooled_variance_with_equal_groups():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (4, 5)) * np.array([[0.5], [1.0], [1.5], [2.0]])
    w = np.array([0.5, -0.5, 0.5, -0.5])
    res = contrast(list(x), w)
    pooled = x.var(axis=1, ddof=1).mean()
    assert res["t"] == pytest.approx(w @ x.mean(axis=1) / np.sqrt(pooled * (w**2).sum() / 5))


def test_contrast_small_groups_and_nan():
    res = contrast([[1.0], [0.4, 0.5]], [1, -1])
    assert res["estimate"] == pytest.approx(0.55)
    assert all(np.isnan(res[k]) for k in ("t", "df", "p", "ci_low", "ci_high"))
    dropped = contrast([[1.0, np.nan, 2.0], [0.4, np.inf, 0.5]], [1, -1])
    assert dropped == contrast([[1.0, 2.0], [0.4, 0.5]], [1, -1])
