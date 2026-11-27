"""Metrics and statistical tests."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


def rate(flags) -> float:
    f = np.asarray(flags, dtype=bool)
    return float(f.mean()) if f.size else float("nan")


def clopper_pearson(k: int, n: int, conf: float = 0.95):
    """Exact two-sided binomial CI."""
    if n == 0:
        return (float("nan"), float("nan"))
    a = 1 - conf
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def exceedance_pvalue(k: int, n: int, alpha: float) -> float:
    """One-sided binomial test of H0: FPR <= alpha vs H1: FPR > alpha."""
    if n == 0:
        return float("nan")
    return float(stats.binomtest(k, n, alpha, alternative="greater").pvalue)


def holm(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def wilcoxon_paired(x, y) -> Dict[str, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    if np.allclose(d, 0):
        return {"stat": 0.0, "p": 1.0, "median_diff": 0.0, "n": int(len(d))}
    r = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return {"stat": float(r.statistic), "p": float(r.pvalue),
            "median_diff": float(np.median(d)), "n": int(len(d))}


def friedman(blocks: np.ndarray) -> Dict[str, float]:
    """blocks: (n_blocks, n_methods) matrix of a higher-is-better metric."""
    b = np.asarray(blocks, float)
    r = stats.friedmanchisquare(*[b[:, j] for j in range(b.shape[1])])
    ranks = np.mean(stats.rankdata(-b, axis=1), axis=0)
    return {"chi2": float(r.statistic), "p": float(r.pvalue), "mean_ranks": ranks.tolist()}
