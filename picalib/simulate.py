"""Synthetic simulation study validating Theorems 1-3 and Proposition 1.

Scores are generated as sigmoid(N(mu, 1)). Benign tools differ in mu (tool shift);
attack families differ in mu (attack shift). Everything here is synthetic and is
reported as such in the paper.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from . import conformal as C

TOOLS: Dict[str, float] = {"email": -3.0, "calendar": -2.6, "files": -2.2,
                           "web": -1.6, "code": -1.0, "tickets": -0.4}
FAMILIES: Dict[str, float] = {"override": 2.0, "role-play": 1.0, "encoded": 0.0}


def _scores(rng, mu, n):
    return 1.0 / (1.0 + np.exp(-rng.normal(mu, 1.0, size=n)))


@dataclass
class SimConfig:
    seed: int = 2026
    reps: int = 2000
    n_cal: int = 300
    n_test: int = 4000
    alphas: List[float] = field(default_factory=lambda: [0.05, 0.01])
    delta: float = 0.1


def s1_pooled_vs_tool(cfg: SimConfig) -> dict:
    """Prop. 1 and Thm. 1: pooled vs tool-conditional calibration, plus an unseen tool."""
    rng = np.random.default_rng(cfg.seed)
    tools = list(TOOLS)
    out = {}
    for alpha in cfg.alphas:
        fpr = {m: {t: [] for t in tools} for m in ["pooled", "per_tool", "pac", "pooled_unseen"]}
        for _ in range(cfg.reps):
            cal = {t: _scores(rng, TOOLS[t], cfg.n_cal) for t in tools}
            test = {t: _scores(rng, TOOLS[t], cfg.n_test) for t in tools}
            pooled = C.split_conformal_threshold(np.concatenate(list(cal.values())), alpha)
            for t in tools:
                fpr["pooled"][t].append(float((test[t] > pooled).mean()))
                fpr["per_tool"][t].append(float((test[t] > C.split_conformal_threshold(cal[t], alpha)).mean()))
                fpr["pac"][t].append(float((test[t] > C.pac_threshold(cal[t], alpha, cfg.delta)).mean()))
                others = np.concatenate([cal[u] for u in tools if u != t])
                fpr["pooled_unseen"][t].append(float((test[t] > C.split_conformal_threshold(others, alpha)).mean()))
        summ = {}
        for m, d in fpr.items():
            summ[m] = {t: {"mean": float(np.mean(v)), "p_exceed": float(np.mean(np.array(v) > alpha)),
                           "q90": float(np.quantile(v, 0.9))} for t, v in d.items()}
            summ[m]["_max_mean"] = float(max(summ[m][t]["mean"] for t in tools))
        out[str(alpha)] = summ
    return out


def s2_poisoning(cfg: SimConfig, n: int = 1000, alpha: float = 0.01, reps: int = 400,
                 miss: float = 0.2, false_flag: float = 0.03) -> dict:
    """Thms 2-3 and Prop. 2 on a new tool ('web'), plus audit evasion and a noisy auditor.

    Adversaries
      sup     : planted points at the score supremum (1.0), recognisable as injections
      spread  : planted injections with scores spread between the benign (1-2alpha)-quantile
                and 1, recognisable as injections
      evade   : same scores as `spread` but NOT recognisable by the auditor (high-scoring
                benign-looking text)
      flood   : planted points at 0 (false-alarm flooding)
    Rules: naive split CP, PR-CP (A = A_max), PR-CP + perfect audit, PR-CP + noisy audit,
    capped transfer from a higher-scoring known tool ('code') and a lower-scoring one ('files').
    Audit budget B = max(A, ceil(2 alpha n)), as in the real-data protocol.
    """
    rng = np.random.default_rng(cfg.seed + 1)
    mu_b, mu_a = TOOLS["web"], FAMILIES["role-play"]
    A = C.max_tolerable_poison(n, alpha)
    B = max(A, int(np.ceil(2 * alpha * n)))
    a_star = C.capture_count(n, alpha)
    top = int(round(2 * alpha * n))
    grid = sorted(set(np.linspace(0, top, 11).round().astype(int).tolist()) | {A, a_star})
    q_lo = float(np.quantile(_scores(rng, mu_b, 200000), 1 - 2 * alpha))
    prior = {t: C.split_conformal_threshold(_scores(rng, TOOLS[t], 1000), alpha) for t in ("code", "files")}
    res = {"n": n, "alpha": alpha, "A": A, "B": B, "a_star": a_star, "q_lo": q_lo, "prior": prior,
           "miss": miss, "false_flag": false_flag, "rows": []}
    methods = ["naive", "robust", "audit", "audit_noisy", "capped_code", "capped_files"]
    for adv in ["sup", "spread", "evade", "flood"]:
        for a in grid:
            acc = {k: {"fpr": [], "tpr": []} for k in methods}
            for _ in range(reps):
                ben = _scores(rng, mu_b, n - a)
                if adv == "sup":
                    poison = np.full(a, 1.0)
                elif adv == "flood":
                    poison = np.full(a, 0.0)
                else:
                    poison = rng.uniform(q_lo, 1.0, size=a)
                pool = np.concatenate([ben, poison])
                recog = np.r_[np.zeros(n - a, bool), np.full(a, adv != "evade")]
                tb, ta = _scores(rng, mu_b, cfg.n_test), _scores(rng, mu_a, cfg.n_test)
                taus = {"naive": C.split_conformal_threshold(pool, alpha),
                        "robust": C.robust_threshold(pool, alpha, A),
                        "audit": C.audited_robust_threshold(pool, recog, alpha, A, B, rng=rng),
                        "audit_noisy": C.audited_robust_threshold(pool, recog, alpha, A, B, miss, false_flag, rng),
                        "capped_code": C.capped_transfer_threshold(pool, alpha, prior["code"]),
                        "capped_files": C.capped_transfer_threshold(pool, alpha, prior["files"])}
                for k, tau in taus.items():
                    acc[k]["fpr"].append(float((tb > tau).mean()))
                    acc[k]["tpr"].append(float((ta > tau).mean()))
            for k, v in acc.items():
                res["rows"].append({"adversary": adv, "a": int(a), "eps": a / n, "method": k,
                                    "fpr": float(np.mean(v["fpr"])), "tpr": float(np.mean(v["tpr"]))})
    return res


def s3_cost_of_robustness(cfg: SimConfig, n: int = 1000, alpha: float = 0.01, reps: int = 1000) -> dict:
    """TPR lost by the robust rank when there is no attack, as a function of A."""
    rng = np.random.default_rng(cfg.seed + 2)
    rows = []
    for A in [0, 2, 5, 10, C.max_tolerable_poison(n, alpha)]:
        tpr, fpr = [], []
        for _ in range(reps):
            pool = _scores(rng, TOOLS["web"], n)
            tau = C.robust_threshold(pool, alpha, A)
            tpr.append(float((_scores(rng, FAMILIES["role-play"], cfg.n_test) > tau).mean()))
            fpr.append(float((_scores(rng, TOOLS["web"], cfg.n_test) > tau).mean()))
        rows.append({"A": A, "tpr": float(np.mean(tpr)), "fpr": float(np.mean(fpr)),
                     "alpha_eff_theory": alpha * (1 - A / (n + 1))})
    return {"n": n, "alpha": alpha, "rows": rows}


def s4_runtime(sizes=(10**3, 10**4, 10**5, 10**6), seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        x = rng.random(n)
        t0 = time.perf_counter()
        for _ in range(5):
            C.robust_threshold(x, 0.01, 10)
        rows.append({"n": n, "seconds": (time.perf_counter() - t0) / 5})
    return {"rows": rows}


def run_all(path: str, cfg: SimConfig = SimConfig()) -> dict:
    out = {"config": cfg.__dict__, "s1": s1_pooled_vs_tool(cfg), "s2": s2_poisoning(cfg),
           "s2_alpha05": s2_poisoning(cfg, alpha=0.05), "s3": s3_cost_of_robustness(cfg),
           "s4": s4_runtime(), "A_max_table": {f"n={n},a={a}": C.max_tolerable_poison(n, a)
                                               for n in (200, 500, 1000, 5000) for a in (0.01, 0.05, 0.1)}}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out
