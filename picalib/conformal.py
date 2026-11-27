"""Threshold calibration for prompt-injection detectors.

Convention: a detector returns a score s(x) in R (higher = more likely injected).
An output is BLOCKED iff s(x) > tau. FPR(tau) = P(S > tau) for a benign score S.

All rules below except `capped_transfer_threshold` are order-statistic (rank) rules:
tau = r-th smallest calibration score (1-indexed); r > n gives tau = +inf (block nothing).
Ranks are computed in exact rational arithmetic (no floating-point rounding).

split_conformal_rank   r = ceil((n+1)(1-alpha))                 marginal FPR <= alpha   (Thm 1)
pac_rank               smallest r with P(Beta(n+1-r, r) > alpha) <= delta
                       (training-conditional; = Neyman-Pearson umbrella, Tong et al. 2018)
pac_min_n              smallest n with a finite PAC threshold: (1-alpha)^n <= delta
robust_rank            r = ceil((1-alpha)(n+1) + alpha*A)       FPR <= alpha under <= A planted
                       points (Thm 2) - exact validity under false-alarm flooding
max_tolerable_poison   A_max(n, alpha): largest A with robust_rank <= n - A (Thm 3)
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, Hashable, Iterable, Optional

import numpy as np
from scipy import stats

INF = float("inf")


def _frac(x: float) -> Fraction:
    return Fraction(str(x))  # exact decimal value of alpha as written, e.g. 0.05 -> 1/20


def _ceil(q: Fraction) -> int:
    return -((-q.numerator) // q.denominator)


# ----------------------------------------------------------------------------- ranks
def split_conformal_rank(n: int, alpha: float) -> int:
    _check(n, alpha)
    return _ceil((n + 1) * (1 - _frac(alpha)))


def pac_rank(n: int, alpha: float, delta: float) -> int:
    """Smallest rank r >= r_CP with P(FPR(S_(r)) > alpha) <= delta, else n + 1.

    For continuous scores FPR(S_(r)) ~ Beta(n+1-r, r); for discrete/tied scores the
    rule is conservative (FPR is stochastically smaller).
    """
    _check(n, alpha)
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0,1)")
    for r in range(max(split_conformal_rank(n, alpha), 1), n + 1):
        if stats.beta.sf(alpha, n + 1 - r, r) <= delta:
            return r
    return n + 1


def pac_min_n(alpha: float, delta: float) -> int:
    """Smallest n with a finite PAC threshold: (1-alpha)^n <= delta."""
    return int(math.ceil(math.log(delta) / math.log(1 - alpha) - 1e-12))


def robust_rank(n: int, alpha: float, A: int) -> int:
    _check(n, alpha)
    if A < 0:
        raise ValueError("A must be >= 0")
    a = _frac(alpha)
    return _ceil((1 - a) * (n + 1) + a * A)


def max_tolerable_poison(n: int, alpha: float) -> int:
    """Largest A with robust_rank(n, alpha, A) <= n - A (else -1)."""
    best = -1
    for A in range(0, n + 1):
        if robust_rank(n, alpha, A) <= n - A:
            best = A
        else:
            break
    return best


def capture_count(n: int, alpha: float) -> int:
    """Planted high points that capture split conformal: a* = n - r_CP + 1."""
    return n - split_conformal_rank(n, alpha) + 1


def min_n_for_finite(alpha: float) -> int:
    """Smallest n with a finite split-conformal threshold: n >= (1-alpha)/alpha."""
    a = _frac(alpha)
    return _ceil((1 - a) / a)


# ------------------------------------------------------------------------ thresholds
def order_stat(scores, r: int) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    if r > len(s):
        return INF
    if r < 1:
        return -INF
    return float(s[r - 1])


def split_conformal_threshold(scores, alpha: float) -> float:
    s = np.asarray(scores, dtype=float)
    return order_stat(s, split_conformal_rank(len(s), alpha))


def empirical_quantile_threshold(scores, alpha: float) -> float:
    """Baseline without the conformal +1 correction (np.quantile, linear interpolation)."""
    return float(np.quantile(np.asarray(scores, dtype=float), 1 - alpha))


def pac_threshold(scores, alpha: float, delta: float) -> float:
    s = np.asarray(scores, dtype=float)
    return order_stat(s, pac_rank(len(s), alpha, delta))


def robust_threshold(pool_scores, alpha: float, A: int) -> float:
    s = np.asarray(pool_scores, dtype=float)
    return order_stat(s, robust_rank(len(s), alpha, A))


def audited_robust_threshold(pool_scores, is_attack, alpha: float, A: int, budget: int,
                             miss_rate: float = 0.0, false_flag_rate: float = 0.0,
                             rng: Optional[np.random.Generator] = None, return_info: bool = False):
    """Audit the `budget` highest-scoring pool points and drop the ones the auditor flags.

    `is_attack` marks points the auditor *can* recognise as planted (true injections). An
    auditor misses a recognisable plant with prob. miss_rate and wrongly flags a benign
    point with prob. false_flag_rate. Validity (Prop. 2) requires false_flag_rate = 0:
    removing benign points selected by value biases the threshold downwards.
    """
    rng = rng or np.random.default_rng(0)
    s = np.asarray(pool_scores, dtype=float)
    y = np.asarray(is_attack, dtype=bool)
    audit = np.argsort(-s, kind="stable")[: max(0, int(budget))]
    flag = np.where(y[audit], rng.random(len(audit)) >= miss_rate, rng.random(len(audit)) < false_flag_rate)
    drop = audit[flag]
    keep = np.ones(len(s), dtype=bool)
    keep[drop] = False
    d_true = int(y[drop].sum())
    A_left = max(0, int(A) - d_true)
    tau = robust_threshold(s[keep], alpha, A_left)
    if return_info:
        return tau, {"removed": int(len(drop)), "removed_attacks": d_true,
                     "budget_violated": d_true > A}
    return tau


def capped_transfer_threshold(pool_scores, alpha: float, tau_prior: float) -> float:
    """Label-free, non-rank rule: min(split CP on the pool, threshold of a similar known tool).

    Capture-free whenever tau_prior is finite; FPR-valid only if tau_prior is at least the
    new tool's benign (1-alpha)-quantile (no guarantee otherwise).
    """
    return min(split_conformal_threshold(pool_scores, alpha), float(tau_prior))


def fixed_quantile_threshold(reference_scores, q: float = 0.99) -> float:
    """Baseline: empirical q-quantile of one reference benign source (no guarantee)."""
    return float(np.quantile(np.asarray(reference_scores, dtype=float), q))


# ------------------------------------------------------------- group (tool) calibration
def mondrian_thresholds(scores, groups, alpha: float, rule: str = "marginal", delta: float = 0.1,
                        A: Optional[Dict[Hashable, int]] = None) -> Dict[Hashable, float]:
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups)
    out: Dict[Hashable, float] = {}
    for grp in _unique(g):
        sg = s[g == grp]
        if rule == "marginal":
            out[grp] = split_conformal_threshold(sg, alpha)
        elif rule == "pac":
            out[grp] = pac_threshold(sg, alpha, delta)
        elif rule == "robust":
            out[grp] = robust_threshold(sg, alpha, int((A or {}).get(grp, 0)))
        else:
            raise ValueError(rule)
    return out


def apply_thresholds(scores, groups, thresholds: Dict[Hashable, float], default: float = INF):
    s = np.asarray(scores, dtype=float)
    g = np.asarray(groups)
    tau = np.array([thresholds.get(x, default) for x in g], dtype=float)
    return s > tau


def _check(n: int, alpha: float) -> None:
    if n < 0:
        raise ValueError("n must be >= 0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")


def _unique(a: Iterable):
    seen, out = set(), []
    for x in a:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
