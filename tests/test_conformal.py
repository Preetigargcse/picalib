import math

import numpy as np
import pytest
from scipy import stats

from picalib import conformal as C


def test_ranks_exact_arithmetic():
    assert C.split_conformal_rank(99, 0.01) == 99
    assert C.split_conformal_rank(98, 0.01) == 99          # > n -> +inf threshold
    assert C.split_conformal_rank(999, 0.01) == 990         # (1000*0.99) is an integer: no round-up
    assert C.min_n_for_finite(0.01) == 99
    assert C.min_n_for_finite(0.05) == 19
    assert C.pac_min_n(0.05, 0.1) == 45
    assert C.pac_min_n(0.01, 0.1) == 230
    assert C.capture_count(1000, 0.01) == 10
    assert C.capture_count(1000, 0.05) == 50
    assert math.isinf(C.split_conformal_threshold(np.arange(98), 0.01))


def test_marginal_validity_monte_carlo():
    rng = np.random.default_rng(0)
    n, alpha, reps = 199, 0.05, 200000
    cal = rng.random((reps, n), dtype=np.float32)
    test = rng.random(reps, dtype=np.float32)
    r = C.split_conformal_rank(n, alpha)
    tau = np.partition(cal, r - 1, axis=1)[:, r - 1]
    fpr = (test > tau).mean()
    se = math.sqrt(alpha * (1 - alpha) / reps)
    assert fpr <= alpha + 3 * se
    assert fpr >= alpha - 1 / (n + 1) - 3 * se


def test_pac_delta_validity():
    rng = np.random.default_rng(5)
    for n in (50, 100, 300):
        r = C.pac_rank(n, 0.05, 0.1)
        if r > n:
            continue
        reps = 20000
        u = np.partition(rng.random((reps, n)), r - 1, axis=1)[:, r - 1]
        fpr = 1 - u                                         # exact FPR for Uniform scores
        p = (fpr > 0.05).mean()
        assert p <= 0.1 + 3 * math.sqrt(0.1 * 0.9 / reps)


def test_pac_discrete_scores_conservative():
    rng = np.random.default_rng(6)
    n, reps = 200, 5000
    r = C.pac_rank(n, 0.05, 0.1)
    vals = np.arange(20) / 20
    exceed = 0
    for _ in range(reps):
        cal = rng.choice(vals, size=n)
        tau = np.sort(cal)[r - 1]
        exceed += (vals > tau).mean() > 0.05               # uniform over 20 atoms -> exact FPR
    assert exceed / reps <= 0.1 + 0.015


def test_robust_validity_under_flooding_exact():
    # Thm 2 / Thm 3(i): planted points below all benign scores; exact FPR = 1-(r-a)/(m+1)
    n, alpha, A = 1000, 0.01, 8
    r = C.robust_rank(n, alpha, A)
    for a in range(A + 1):
        m = n - a
        assert 1 - (r - a) / (m + 1) <= alpha + 1e-12
    r0 = C.split_conformal_rank(n, alpha)
    assert 1 - (r0 - A) / (n - A + 1) > alpha                # split CP is NOT exactly valid


def test_robust_validity_monte_carlo():
    rng = np.random.default_rng(1)
    n, alpha, A, reps = 400, 0.05, 15, 40000
    r = C.robust_rank(n, alpha, A)
    ben = rng.random((reps, n - A))
    pool = np.concatenate([ben, np.full((reps, A), -1.0)], axis=1)
    tau = np.partition(pool, r - 1, axis=1)[:, r - 1]
    fpr = (rng.random(reps) > tau).mean()
    assert fpr <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / reps)


def test_capture_and_dominance():
    rng = np.random.default_rng(2)
    n, alpha = 1000, 0.01
    A = C.max_tolerable_poison(n, alpha)
    ben = rng.random(n - A)
    pool = np.concatenate([ben, np.full(A, 10.0)])
    tau = C.robust_threshold(pool, alpha, A)
    assert tau <= np.sort(ben)[C.robust_rank(n, alpha, A) - 1] < 10.0
    a_star = C.capture_count(n, alpha)
    pool2 = np.concatenate([rng.random(n - a_star), np.full(a_star, 10.0)])
    assert C.split_conformal_threshold(pool2, alpha) == 10.0
    # Corollary: PR-CP's capture-free range is contained in split CP's
    for nn in (50, 200, 1000, 5000):
        for al in (0.01, 0.05, 0.1):
            assert C.max_tolerable_poison(nn, al) <= C.capture_count(nn, al) - 1


def test_max_tolerable_matches_closed_form():
    for n in (200, 1000, 5000):
        for alpha in (0.01, 0.05, 0.1):
            A = C.max_tolerable_poison(n, alpha)
            approx = (alpha * n - (1 - alpha)) / (1 + alpha)
            assert abs(A - approx) <= 2


def test_audit_validity_and_evasion():
    rng = np.random.default_rng(3)
    n, alpha, A = 1000, 0.01, 30
    ben = rng.random(n - A)
    pool = np.concatenate([ben, np.full(A, 2.0)])
    # recognisable plants are removed -> no capture
    lab = np.r_[np.zeros(n - A, bool), np.ones(A, bool)]
    assert C.audited_robust_threshold(pool, lab, alpha, A, budget=40) < 2.0
    # plants the auditor cannot recognise (labelled benign) are kept -> captured
    assert C.audited_robust_threshold(pool, np.zeros(n, bool), alpha, A, budget=40) == 2.0
    _, info = C.audited_robust_threshold(pool, lab, alpha, 5, budget=40, return_info=True)
    assert info["budget_violated"]


def test_capped_transfer():
    pool = np.r_[np.random.default_rng(4).random(990), np.full(10, 5.0)]
    assert C.capped_transfer_threshold(pool, 0.01, 0.99) == 0.99


def test_mondrian_and_apply():
    rng = np.random.default_rng(4)
    s = np.r_[rng.random(200), rng.random(200) + 1]
    g = np.r_[["a"] * 200, ["b"] * 200]
    th = C.mondrian_thresholds(s, g, 0.05)
    assert th["b"] > th["a"]
    assert C.apply_thresholds(s, g, th).mean() < 0.1
    with pytest.raises(ValueError):
        C.mondrian_thresholds(s, g, 0.05, rule="bogus")
