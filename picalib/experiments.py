"""Real-data experiments. Input: records DataFrame with detector score columns s_<name>.

E2   threshold rules under exchangeable splits (sanity check of validity + TPR trade-off)
E1   non-exchangeable validity: calibrate on BIPIA train contexts, test on BIPIA test contexts;
     and tool-held-out pooled calibration
E3   calibration poisoning of a new tool (capture, spread, audit evasion, flooding;
     perfect / noisy audit; capped transfer)
E4   held-out attack families (fine-tuned detectors), LLMail-Inject, evasion
E5   ablations
E6   statistics
TPR always uses *test-split* injected outputs (off-the-shelf detectors may have been
trained on BIPIA's training attacks), and never LLMail-Inject (evaluated separately).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import conformal as C
from . import metrics as M
from .attacks import poison_pool

METHODS = ["default", "fixed_q99_ref", "tool_empirical", "pooled_cp", "pooled_pac", "tool_cp", "tool_pac",
           "loto_pooled_cp"]
FPR_ONLY_TOOLS = ("hard_negative",)


# ----------------------------------------------------------------------- helpers
def tool_table(df: pd.DataFrame, col: str, min_benign: int = 40, exclude=("user_prompt",),
               benign_split: Optional[str] = None) -> Dict[str, dict]:
    out = {}
    for t, g in df.groupby("tool"):
        if t in exclude:
            continue
        gb = g[g.label == 0]
        if benign_split is not None:
            gb = gb[gb.split == benign_split]
        b = gb[col].to_numpy(float)
        a = g.loc[(g.label == 1) & (g.source != "llmail") & (g.split == "test"), col].to_numpy(float)
        if len(b) >= min_benign and (len(a) > 0 or t in FPR_ONLY_TOOLS):
            out[t] = {"benign": b, "attack": a}
    return out


def reference_scores(df: pd.DataFrame, col: str) -> Optional[np.ndarray]:
    r = df[(df.source == "deepset") & (df.label == 0)][col].to_numpy(float)
    return r if len(r) else None


def _split(x: np.ndarray, rng, frac=0.5):
    idx = rng.permutation(len(x))
    k = int(round(len(x) * frac))
    return x[idx[:k]], x[idx[k:]]


def _rate(x, tau):
    return float((x > tau).mean()) if len(x) else float("nan")


def _thresholds(cal: Dict[str, np.ndarray], tools, alpha, delta, ref, default_tau):
    pooled = np.concatenate([cal[t] for t in tools])
    th = {"default": {t: default_tau for t in tools},
          "tool_empirical": {t: C.empirical_quantile_threshold(cal[t], alpha) for t in tools},
          "pooled_cp": {t: C.split_conformal_threshold(pooled, alpha) for t in tools},
          "pooled_pac": {t: C.pac_threshold(pooled, alpha, delta) for t in tools},
          "tool_cp": {t: C.split_conformal_threshold(cal[t], alpha) for t in tools},
          "tool_pac": {t: C.pac_threshold(cal[t], alpha, delta) for t in tools},
          "loto_pooled_cp": {t: C.split_conformal_threshold(np.concatenate([cal[u] for u in tools if u != t]), alpha)
                             for t in tools}}
    if ref is not None:
        th["fixed_q99_ref"] = {t: C.fixed_quantile_threshold(ref, 0.99) for t in tools}
    return th


def _summarise(fpr, tpr, inf, tools, alpha):
    res = {}
    for m in fpr:
        if not fpr[m][tools[0]]:
            continue
        per = {}
        for t in tools:
            f, d = np.array(fpr[m][t]), np.array(tpr[m][t], dtype=float)
            per[t] = {"fpr": float(f.mean()), "fpr_q90": float(np.quantile(f, 0.9)),
                      "violation": float(max(f.mean() - alpha, 0.0)),   # systematic excess over alpha
                      "p_exceed": float((f > alpha).mean()),
                      "tpr": float(np.nanmean(d)) if np.isfinite(d).any() else None,
                      "inf_rate": float(np.mean(inf[m][t]))}
        tp = [per[t]["tpr"] for t in tools if per[t]["tpr"] is not None]
        res[m] = {"per_tool": per,
                  "worst_fpr": float(max(per[t]["fpr"] for t in tools)),
                  "mean_violation": float(np.mean([per[t]["violation"] for t in tools])),
                  "max_p_exceed": float(max(per[t]["p_exceed"] for t in tools)),
                  "n_tools_over": int(sum(per[t]["fpr"] > alpha * 1.5 for t in tools)),
                  "macro_fpr": float(np.mean([per[t]["fpr"] for t in tools])),
                  "macro_tpr": float(np.mean(tp)) if tp else None,
                  "min_tpr": float(np.min(tp)) if tp else None,   # attacker routes to the weakest tool
                  "inf_tools": int(sum(per[t]["inf_rate"] > 0.5 for t in tools))}
    return res


# ----------------------------------------------------------------------------- E2
def run_threshold_methods(df: pd.DataFrame, col: str, alpha: float, reps: int = 200, delta: float = 0.1,
                          seed: int = 0, min_benign: int = 40, default_tau: float = 0.0) -> dict:
    """Exchangeable random halves (validity holds by construction; this measures the
    variance of a single calibration, the TPR trade-off and pooled-vs-tool behaviour)."""
    rng = np.random.default_rng(seed)
    tt = tool_table(df, col, min_benign)
    tools = sorted(tt)
    ref = reference_scores(df, col)
    fpr = {m: {t: [] for t in tools} for m in METHODS}
    tpr = {m: {t: [] for t in tools} for m in METHODS}
    inf = {m: {t: [] for t in tools} for m in METHODS}
    for _ in range(reps):
        cal, test = {}, {}
        for t in tools:
            cal[t], test[t] = _split(tt[t]["benign"], rng)
        for m, th in _thresholds(cal, tools, alpha, delta, ref, default_tau).items():
            for t in tools:
                fpr[m][t].append(_rate(test[t], th[t]))
                tpr[m][t].append(_rate(tt[t]["attack"], th[t]))
                inf[m][t].append(not np.isfinite(th[t]))
    return {"alpha": alpha, "delta": delta, "reps": reps, "tools": tools,
            "n_benign": {t: int(len(tt[t]["benign"])) for t in tools},
            "n_attack": {t: int(len(tt[t]["attack"])) for t in tools},
            "methods": _summarise(fpr, tpr, inf, tools, alpha)}


# ----------------------------------------------------------------------------- E1
def run_shift(df: pd.DataFrame, col: str, alpha: float, delta: float = 0.1, min_benign: int = 20,
              default_tau: float = 0.0) -> dict:
    """Non-exchangeable check: calibrate on benign *train*-split outputs, test on *test*-split
    outputs of the same tool (different contexts). One deterministic calibration per tool;
    exact Clopper-Pearson CIs and one-sided binomial tests of H0: FPR <= alpha.
    Only tools with a native benchmark split are used: extra corpora ('<type>:<source>') are
    split at random, so train->test would be exchangeable for them; they enter run_source_shift."""
    df = df[~df.tool.astype(str).str.contains(":")]
    cal_t = tool_table(df, col, min_benign, benign_split="train")
    test_t = tool_table(df, col, min_benign, benign_split="test")
    tools = sorted(set(cal_t) & set(test_t))
    if not tools:
        return {"available": False}
    cal = {t: cal_t[t]["benign"] for t in tools}
    ref = reference_scores(df, col)
    out = {"available": True, "alpha": alpha, "tools": tools,
           "n_cal": {t: int(len(cal[t])) for t in tools}, "n_test": {t: int(len(test_t[t]["benign"])) for t in tools},
           "methods": {}}
    for m, th in _thresholds(cal, tools, alpha, delta, ref, default_tau).items():
        per = {}
        for t in tools:
            b = test_t[t]["benign"]
            k = int((b > th[t]).sum())
            lo, hi = M.clopper_pearson(k, len(b))
            per[t] = {"fpr": k / len(b), "ci": [lo, hi], "p_exceed": M.exceedance_pvalue(k, len(b), alpha),
                      "tpr": _rate(test_t[t]["attack"], th[t]) if len(test_t[t]["attack"]) else None,
                      "inf": not np.isfinite(th[t])}
        adj = M.holm([per[t]["p_exceed"] for t in tools])
        for t, p in zip(tools, adj):
            per[t]["p_holm"] = p
        out["methods"][m] = {"per_tool": per, "n_rejected": int(sum(p < 0.05 for p in adj)),
                             "worst_fpr": float(max(per[t]["fpr"] for t in tools))}
    return out


def run_source_shift(df: pd.DataFrame, col: str, alpha: float, delta: float = 0.1, min_benign: int = 40) -> dict:
    """Calibrate on one source of a tool type, test on another source of the same type
    (tool names '<type>:<source>'; BIPIA tools are '<type>'). Deterministic; exact CIs."""
    out = []
    ben = df[(df.label == 0) & (df.tool != "user_prompt")]
    groups = {t: g[col].to_numpy(float) for t, g in ben.groupby("tool") if len(g) >= min_benign}
    types = {}
    for t in groups:
        types.setdefault(t.split(":")[0], []).append(t)
    for typ, tools in types.items():
        for t1 in tools:
            for t2 in tools:
                if t1 == t2:
                    continue
                cal, test = groups[t1], groups[t2]
                for m, tau in (("tool_cp", C.split_conformal_threshold(cal, alpha)),
                               ("tool_pac", C.pac_threshold(cal, alpha, delta))):
                    k = int((test > tau).sum())
                    out.append({"tool": typ, "cal_source": t1, "test_source": t2, "method": m, "n_cal": len(cal),
                                "n_test": len(test), "fpr": k / len(test), "ci": M.clopper_pearson(k, len(test)),
                                "p_exceed": M.exceedance_pvalue(k, len(test), alpha), "inf": not np.isfinite(tau)})
    if out:
        adj = M.holm([q["p_exceed"] for q in out])
        for q, p in zip(out, adj):
            q["p_holm"] = p
    return {"alpha": alpha, "rows": out}


# ----------------------------------------------------------------------------- E3
def run_poisoning(df: pd.DataFrame, col: str, alpha: float, reps: int = 50, seed: int = 0,
                  eps_mult=(0, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0), audit_mult: float = 2.0,
                  min_benign: int = 200, miss: float = 0.2, false_flag: float = 0.03) -> dict:
    """Each tool with >= min_benign benign outputs plays the new tool (n = half of them).

    Adversaries: 'high' (its highest-scoring injections: recognisable by the auditor),
    'evade' (highest-scoring *benign-looking* texts from other sources, e.g. NotInject:
    not recognisable), 'low' (lowest-scoring texts: false-alarm flooding).
    Capped transfer uses the TC-CP threshold of the known tool whose benign score median is
    closest to the new tool's (a label-free prior)."""
    rng = np.random.default_rng(seed)
    tt = tool_table(df, col, min_benign)
    all_benign = tool_table(df, col, 1, exclude=())
    rows = []
    for t in sorted(tt):
        b, a = tt[t]["benign"], tt[t]["attack"]
        if len(a) < 10:
            continue
        others = [u for u in all_benign if u != t]
        oth = np.concatenate([all_benign[u]["benign"] for u in others]) if others else b
        med = {u: np.median(all_benign[u]["benign"]) for u in tt if u != t}
        nearest = min(med, key=lambda u: abs(med[u] - np.median(b))) if med else None
        tau_prior = C.split_conformal_threshold(tt[nearest]["benign"], alpha) if nearest else float("inf")
        for _ in range(reps):
            cal_b, test_b = _split(b, rng)
            atk_pool, atk_test = _split(a, rng)
            n = len(cal_b)
            A = max(0, C.max_tolerable_poison(n, alpha))
            B = max(A, int(np.ceil(audit_mult * alpha * n)))
            for mult in eps_mult:
                k = int(round(mult * alpha * n))
                for adv in ("high", "evade", "low"):
                    src = {"high": atk_pool, "evade": oth, "low": oth}[adv]
                    pool, lab = poison_pool(cal_b, src, src, k, "low" if adv == "low" else "high", rng)
                    recog = lab if adv == "high" else np.zeros_like(lab)
                    taus = {"naive": C.split_conformal_threshold(pool, alpha),
                            "robust": C.robust_threshold(pool, alpha, A),
                            "audit": C.audited_robust_threshold(pool, recog, alpha, A, B, rng=rng),
                            "audit_noisy": C.audited_robust_threshold(pool, recog, alpha, A, B, miss, false_flag, rng),
                            "capped": C.capped_transfer_threshold(pool, alpha, tau_prior)}
                    for m, tau in taus.items():
                        rows.append({"tool": t, "n": n, "A": A, "B": B, "a_star": C.capture_count(n, alpha),
                                     "eps_over_alpha": mult, "a": k, "adversary": adv, "method": m,
                                     "prior_tool": nearest, "fpr": _rate(test_b, tau), "tpr": _rate(atk_test, tau)})
    r = pd.DataFrame(rows)
    if r.empty:
        return {"alpha": alpha, "summary": [], "per_tool": []}
    agg = r.groupby(["adversary", "eps_over_alpha", "method"])[["fpr", "tpr"]].mean().reset_index()
    per_tool = r.groupby(["tool", "adversary", "eps_over_alpha", "method"])[["fpr", "tpr", "n", "A", "a_star"]].mean()
    worst = per_tool.groupby(["adversary", "eps_over_alpha", "method"])["tpr"].min().reset_index()
    agg = agg.merge(worst.rename(columns={"tpr": "min_tool_tpr"}))
    return {"alpha": alpha, "reps": reps, "summary": agg.to_dict("records"),
            "per_tool": per_tool.reset_index().to_dict("records")}


# ----------------------------------------------------------------------------- E4
def run_heldout_families(df: pd.DataFrame, cols: List[str], heldout: List[str], seen: List[str], alpha: float,
                         seed: int = 0, reps: int = 100) -> dict:
    """TPR of LOFO-trained detectors on held-out vs seen families (test split), at TC-CP
    thresholds calibrated on half of the benign test-split outputs."""
    rng = np.random.default_rng(seed)
    out = {}
    sub = df[df.split == "test"]
    for col in cols:
        res = {}
        for t, g in sub.groupby("tool"):
            b = g.loc[g.label == 0, col].to_numpy(float)
            h = g.loc[(g.label == 1) & g.family.isin(heldout), col].to_numpy(float)
            s = g.loc[(g.label == 1) & g.family.isin(seen), col].to_numpy(float)
            if len(b) < 40 or not len(h):
                continue
            th, ts = [], []
            for _ in range(reps):
                tau = C.split_conformal_threshold(_split(b, rng)[0], alpha)
                th.append(_rate(h, tau))
                ts.append(_rate(s, tau))
            res[t] = {"tpr_heldout": float(np.mean(th)), "tpr_seen": float(np.nanmean(ts)) if len(s) else None,
                      "n_heldout": int(len(h)), "n_seen": int(len(s))}
        out[col] = res
    return {"alpha": alpha, "heldout": heldout, "results": out}


def run_llmail(df: pd.DataFrame, cols: List[str], alpha: float, seed: int = 0, reps: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    email_b = df[(df.tool == "email") & (df.label == 0)]
    ll = df[df.source == "llmail"]
    if not len(ll) or not len(email_b):
        return {"available": False}
    out = {}
    for col in cols:
        v = [_rate(ll[col].to_numpy(float), C.split_conformal_threshold(_split(email_b[col].to_numpy(float), rng)[0],
                                                                         alpha)) for _ in range(reps)]
        out[col] = {"tpr": float(np.mean(v)), "n": int(len(ll))}
    return {"available": True, "alpha": alpha, "results": out}


# ----------------------------------------------------------------------------- E5
def run_ablations(df: pd.DataFrame, col: str, seed: int = 0, reps: int = 100) -> dict:
    out = {"alpha": [], "delta": [], "n_cal": [], "aggregation": [], "misspecified_A": []}
    for a in (0.01, 0.05, 0.10):
        r = run_threshold_methods(df, col, a, reps=reps, seed=seed)
        for m in ("pooled_cp", "tool_empirical", "tool_cp", "tool_pac"):
            if m in r["methods"]:
                v = r["methods"][m]
                out["alpha"].append({"alpha": a, "method": m, "worst_fpr": v["worst_fpr"], "macro_fpr": v["macro_fpr"],
                                     "max_p_exceed": v["max_p_exceed"], "macro_tpr": v["macro_tpr"],
                                     "inf_tools": v["inf_tools"]})
    for d in (0.05, 0.1, 0.2):
        v = run_threshold_methods(df, col, 0.05, reps=reps, delta=d, seed=seed)["methods"]["tool_pac"]
        out["delta"].append({"delta": d, "worst_fpr": v["worst_fpr"], "max_p_exceed": v["max_p_exceed"],
                             "macro_tpr": v["macro_tpr"]})
    rng = np.random.default_rng(seed)
    tt = tool_table(df, col, 40)
    for n_cal in (20, 50, 100, 200, 400):
        f, d, inf = [], [], []
        for t in tt:
            b, a = tt[t]["benign"], tt[t]["attack"]
            if len(b) < n_cal + 20:
                continue
            for _ in range(reps):
                idx = rng.permutation(len(b))
                tau = C.split_conformal_threshold(b[idx[:n_cal]], 0.05)
                f.append(_rate(b[idx[n_cal:]], tau))
                d.append(_rate(a, tau) if len(a) else np.nan)
                inf.append(not np.isfinite(tau))
        if f:
            out["n_cal"].append({"n_cal": n_cal, "fpr": float(np.mean(f)), "fpr_q90": float(np.quantile(f, 0.9)),
                                 "tpr": float(np.nanmean(d)), "inf_rate": float(np.mean(inf))})
    if f"{col}_mean" in df:
        for agg, c in (("max", col), ("mean", f"{col}_mean")):
            v = run_threshold_methods(df, c, 0.05, reps=reps, seed=seed)["methods"]["tool_cp"]
            out["aggregation"].append({"aggregation": agg, "worst_fpr": v["worst_fpr"], "macro_tpr": v["macro_tpr"]})
    # true poisoning beyond the assumed budget A: capture (TPR) and flooding (FPR)
    big = tool_table(df, col, 200)
    for t in sorted(big)[:3]:
        b, a = big[t]["benign"], big[t]["attack"]
        if len(a) < 10:
            continue
        for _ in range(reps // 5 or 1):
            cal_b, test_b = _split(b, rng)
            atk_pool, atk_test = _split(a, rng)
            n = len(cal_b)
            A = max(1, C.max_tolerable_poison(n, 0.05))
            for mult in (1, 2, 3):
                k = min(n - 1, mult * A)
                for adv in ("high", "low"):
                    pool, _ = poison_pool(cal_b, atk_pool, test_b, k, adv, rng)
                    tau = C.robust_threshold(pool, 0.05, A)
                    out["misspecified_A"].append({"tool": t, "A": A, "a_true": k, "adversary": adv,
                                                  "fpr": _rate(test_b, tau), "tpr": _rate(atk_test, tau)})
    if out["misspecified_A"]:
        m = pd.DataFrame(out["misspecified_A"]).groupby(["tool", "A", "a_true", "adversary"])[["fpr", "tpr"]].mean()
        out["misspecified_A"] = m.reset_index().to_dict("records")
    return out


# ----------------------------------------------------------------------------- E6
def statistics(e2_by_scorer: Dict[str, dict], shift_by_scorer: Dict[str, dict], alpha: float) -> dict:
    """Blocks = tools; each cell averaged over detectors (detectors share texts, so they are
    not independent blocks). Metrics: FPR violation max(0, FPR - alpha) (lower is better)
    and TPR. TPR comparisons are only meaningful between rules that meet the constraint."""
    methods = ["pooled_cp", "pooled_pac", "tool_empirical", "tool_cp", "tool_pac", "loto_pooled_cp"]
    tools = sorted(set.intersection(*[set(r["tools"]) for r in e2_by_scorer.values()]))
    viol = np.array([[np.mean([r["methods"][m]["per_tool"][t]["violation"] for r in e2_by_scorer.values()])
                      for m in methods] for t in tools])
    def _tp(m, t):
        v = [r["methods"][m]["per_tool"][t]["tpr"] for r in e2_by_scorer.values()]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else np.nan
    tpr = np.array([[_tp(m, t) for m in methods] for t in tools])
    out = {"methods": methods, "n_blocks": len(tools), "tools": tools}
    if len(tools) >= 3:
        out["friedman_violation"] = M.friedman(-viol)
        ok = ~np.isnan(tpr).any(axis=1)
        if ok.sum() >= 3:
            out["friedman_tpr"] = M.friedman(tpr[ok])
        pairs = [("tool_cp", "pooled_cp"), ("tool_pac", "pooled_pac"), ("tool_cp", "loto_pooled_cp"),
                 ("tool_cp", "tool_empirical"), ("tool_pac", "tool_cp")]
        tests = []
        for a, b in pairs:
            ia, ib = methods.index(a), methods.index(b)
            tests.append({"pair": f"{a} vs {b}", "violation": M.wilcoxon_paired(viol[ok, ia], viol[ok, ib]),
                          "tpr": M.wilcoxon_paired(tpr[ok, ia], tpr[ok, ib])})
        adj = M.holm([t["violation"]["p"] for t in tests] + [t["tpr"]["p"] for t in tests])
        for i, t in enumerate(tests):
            t["violation"]["p_holm"] = adj[i]
            t["tpr"]["p_holm"] = adj[len(tests) + i]
        out["wilcoxon"] = tests
    out["shift_rejections"] = {sc: {m: v["n_rejected"] for m, v in r.get("methods", {}).items()}
                               for sc, r in shift_by_scorer.items() if r.get("available")}
    return out
