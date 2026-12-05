"""Paired comparisons and block bootstrap intervals (plan Section 8).

Each tile's metric is averaged over runs first. The Wilcoxon signed-rank test then runs across
tiles, with Holm correction over a family of tests. The matched-pairs rank-biserial correlation
is the effect size. 95% CIs bootstrap the mean over spatial blocks of block-level means.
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


def block_means(values: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Mean of the finite values in each block. Blocks without a finite value are dropped."""
    s = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(blocks)).mean()
    return s.dropna().to_numpy()


def block_ci(
    values: np.ndarray,
    blocks: np.ndarray,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap CI of the mean over block-level means (BCa, `scipy.stats.bootstrap`)."""
    means = block_means(values, blocks)
    if means.size < 2 or np.all(means == means[0]):
        return float("nan"), float("nan")
    res = stats.bootstrap(
        (means,),
        np.mean,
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
