"""Paired comparisons and block bootstrap intervals (plan Section 8).

Each tile's metric is averaged over runs first. The Wilcoxon signed-rank test then runs across
tiles, with Holm correction over a family of tests. The matched-pairs rank-biserial correlation
is the effect size. 95% CIs of a mean over tiles resample whole spatial blocks (BCa). The post hoc
seed-level re-analysis compares the run means of two arms with a t-test (`run_test`), and E-A10
tests weighted sums of the run means of four arms (`contrast`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation (Kerby, 2014). Zero differences are dropped."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d) & (d != 0)]
    if d.size == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test of a minus b over pairs where both are finite."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    out = {
        "n_pairs": int(ok.sum()),
        "mean_diff": float(d.mean()) if d.size else float("nan"),
        "median_diff": float(np.median(d)) if d.size else float("nan"),
        "r_rb": rank_biserial(d),
        "w": float("nan"),
        "p": float("nan"),
    }
    if np.any(d != 0):
        res = stats.wilcoxon(d)
        out["w"], out["p"] = float(res.statistic), float(res.pvalue)
    return out


def run_test(a, b, paired: bool = False, confidence: float = 0.95) -> dict:
    """t-test of the mean run value of a minus that of b, with its CI (post hoc re-analysis).

    Welch's t-test (`scipy.stats.ttest_ind`, `equal_var=False`) compares the runs of two arms, and
    the paired t-test (`scipy.stats.ttest_rel`) two values of the same runs, given in the same
    order. Non-finite values are dropped, pairwise when paired. Each side needs two values and a
    nonzero spread, else t, df, p, and the CI are NaN.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if paired:
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
    else:
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    nan = float("nan")
    out = {
        "n_runs_a": int(a.size),
        "n_runs_b": int(b.size),
        "mean_diff": float(a.mean() - b.mean()) if a.size and b.size else nan,
        "sd_a": float(a.std(ddof=1)) if a.size > 1 else nan,
        "sd_b": float(b.std(ddof=1)) if b.size > 1 else nan,
        "t": nan,
        "df": nan,
        "p": nan,
        "ci_low": nan,
        "ci_high": nan,
    }
    spread = np.std(a - b) if paired else np.std(a) + np.std(b)
    if a.size < 2 or b.size < 2 or spread == 0:
        return out
    res = stats.ttest_rel(a, b) if paired else stats.ttest_ind(a, b, equal_var=False)
    ci = res.confidence_interval(confidence)
    out |= {
        "t": float(res.statistic),
        "df": float(res.df),
        "p": float(res.pvalue),
        "ci_low": float(ci.low),
        "ci_high": float(ci.high),
    }
    return out


def contrast(groups, weights, confidence: float = 0.95) -> dict:
    """t-test of a weighted sum of the means of independent groups, with its CI.

    Every group keeps its own variance, and the degrees of freedom follow Welch and Satterthwaite.
    For two groups with the weights 1 and -1 this is Welch's t-test (`run_test`). Non-finite
    values are dropped. Each group needs two values and one of them a nonzero spread, else t, df,
    p, and the CI are NaN.
    """
    x = [np.asarray(g, dtype=float) for g in groups]
    x = [g[np.isfinite(g)] for g in x]
    w, n = np.asarray(weights, dtype=float), np.array([g.size for g in x])
    nan = float("nan")
    out = {k: nan for k in ("estimate", "t", "df", "p", "ci_low", "ci_high")}
    if (n == 0).any():
        return out
    out["estimate"] = float(w @ [g.mean() for g in x])
    if (n < 2).any():
        return out
    v = w**2 * [g.var(ddof=1) for g in x] / n
    if v.sum() == 0:
        return out
    se, df = float(np.sqrt(v.sum())), float(v.sum() ** 2 / (v**2 / (n - 1)).sum())
    t = out["estimate"] / se
    half = float(stats.t.ppf((1 + confidence) / 2, df)) * se
    return out | {
        "t": t,
        "df": df,
        "p": float(2 * stats.t.sf(abs(t), df)),
        "ci_low": out["estimate"] - half,
        "ci_high": out["estimate"] + half,
    }


def block_means(values: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Mean of the finite values in each block. Blocks without a finite value are dropped."""
    s = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(blocks)).mean()
    return s.dropna().to_numpy()


def _ratio(sums: np.ndarray, counts: np.ndarray, axis: int = -1) -> np.ndarray:
    return sums.sum(axis=axis) / counts.sum(axis=axis)


def block_ci(
    values: np.ndarray,
    blocks: np.ndarray,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """BCa bootstrap CI of the mean of the finite values, resampling whole blocks.

    Each resample draws blocks with replacement and takes the mean over the values of the drawn
    blocks: the sum of their block sums over the sum of their counts (`scipy.stats.bootstrap`,
    paired). The interval therefore belongs to the mean over values that the tables report. With
    equal block sizes it is the interval of the mean of the block means.
    """
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    g = pd.Series(v[ok]).groupby(np.asarray(blocks)[ok]).agg(["sum", "count"])
    means = g["sum"] / g["count"]
    if len(g) < 2 or np.all(means == means.iloc[0]):
        return float("nan"), float("nan")
    res = stats.bootstrap(
        (g["sum"].to_numpy(), g["count"].to_numpy(dtype=float)),
        _ratio,
        paired=True,
        vectorized=True,
        n_resamples=n_resamples,
        confidence_level=confidence,
        method="BCa",
        rng=np.random.default_rng(seed),
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def _ratio_diff(a, b, c, d, axis: int = -1) -> np.ndarray:
    return a.sum(axis=axis) / b.sum(axis=axis) - c.sum(axis=axis) / d.sum(axis=axis)


def block_ratio_ci(
    sums: pd.DataFrame,
    num: str,
    den: str,
    other: tuple[str, str] | None = None,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """BCa bootstrap CI of a ratio of sums, resampling whole blocks.

    `sums` holds one row per block with the block sums of the numerator `num` and the
    denominator `den`. With `other` (numerator and denominator columns of a second ratio over the
    same blocks), the CI is that of the paired difference of the two ratios.
    """
    cols = [num, den, *(other or ())]
    arrays = tuple(sums[c].to_numpy(dtype=float) for c in cols)
    if len(sums) < 2:
        return float("nan"), float("nan")
    res = stats.bootstrap(
        arrays,
        _ratio if other is None else _ratio_diff,
        paired=True,
        vectorized=True,
        n_resamples=n_resamples,
        confidence_level=confidence,
        method="BCa",
        rng=np.random.default_rng(seed),
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def holm(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Holm-adjusted p-values. NaN p-values stay NaN and are not part of the family."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], alpha=alpha, method="holm")[1]
    return out
