"""End-to-end pipeline.

    python -m picalib.run --stage all --bipia BIPIA --out results            # Colab, GPU
    python -m picalib.run --stage all --fake --out results_fake              # offline smoke test

Stages: data -> score -> lofo -> experiments -> report. Each stage caches its output, so
an interrupted Colab session can be resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import conformal as C
from . import data as D
from . import experiments as E
from . import report as R


def _dump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def stage_data(a) -> pd.DataFrame:
    path = os.path.join(a.out, "records.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    extra = None
    if a.extra_benign == "default":
        extra = D.EXTRA_DEFAULT
    elif a.extra_benign:
        extra = json.load(open(a.extra_benign))
    df = D.fake_dataset(seed=a.seed) if a.fake else D.build_all(a.bipia, use_agentdojo=not a.no_agentdojo,
                                                                 use_hf=not a.no_hf, seed=a.seed, extra_specs=extra)
    os.makedirs(a.out, exist_ok=True)
    df.to_pickle(path)
    summ = df.groupby(["source", "tool", "label"]).size().unstack(fill_value=0).reset_index()
    summ.columns = [str(c) for c in summ.columns]
    _dump(summ.to_dict("records"), os.path.join(a.out, "dataset_summary.json"))
    print(D.inspect_sources(df))
    return df


def record_environment(a):
    import platform
    import sys
    info = {"python": sys.version, "platform": platform.platform(), "args": vars(a)}
    for mod in ("numpy", "scipy", "pandas", "torch", "transformers", "datasets", "agentdojo"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    _dump(info, os.path.join(a.out, "environment.json"))


def stage_score(a, df: pd.DataFrame) -> pd.DataFrame:
    path = os.path.join(a.out, "scored.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    if a.fake:
        from .scorers import fake_scores
        df = fake_scores(df, "fake_a", seed=1)
        df = fake_scores(df, "fake_b", seed=2)
    else:
        from .scorers import DEFAULT_SCORERS, score_frame
        for name in a.scorers:
            t0 = time.time()
            try:
                df = score_frame(df, name, DEFAULT_SCORERS.get(name, name), cache_dir=os.path.join(a.out, "cache"),
                                 batch_size=a.batch_size)
                print(f"scored {name} in {time.time() - t0:.0f}s")
            except Exception as e:
                if not a.allow_skip:
                    raise RuntimeError(f"scorer {name} failed (use --allow-skip to continue without it)") from e
                print(f"!! scorer {name} failed and is skipped: {e!r}")
    df.to_pickle(path)
    return df


def scorer_cols(df):
    return [c for c in df.columns if c.startswith("s_") and not c.endswith("_mean")]


def stage_lofo(a, df: pd.DataFrame) -> dict:
    """Leave-family-out detectors: train per fold, score the test split, held-out vs seen TPR.
    Off-the-shelf detectors are not reported here (their training data are unknown)."""
    from .train import family_folds, overlap_audit
    path = os.path.join(a.out, "e4_heldout.json")
    folds = {k: v for k, v in family_folds(df, k=a.folds, seed=a.seed).items() if v}
    train_fams = set(df[(df.label == 1) & (df.split == "train")].family)
    out = {"folds": [], "overlap": overlap_audit(df) if "payload" in df else None}
    base_cols = scorer_cols(df)
    for k, held in folds.items():
        seen = sorted(train_fams - set(held))
        if a.fake:
            col = base_cols[0]
        elif a.skip_train:
            continue
        else:
            from .train import train_fold
            from .scorers import score_frame
            mdir = os.path.join(a.out, f"lofo_fold{k}")
            if not os.path.exists(os.path.join(mdir, "config.json")):
                train_fold(df, held, mdir, base=a.base_model, epochs=a.epochs, seed=a.seed)
            test = df[df.split == "test"].copy()
            test = score_frame(test, f"ft_fold{k}", mdir, cache_dir=os.path.join(a.out, "cache"))
            col = f"s_ft_fold{k}"
            df.loc[test.index, col] = test[col]
        r = E.run_heldout_families(df, [col], held, seen, a.alpha, seed=a.seed, reps=a.reps_small)
        r["fold"] = k
        out["folds"].append(r)
    out["llmail"] = E.run_llmail(df, base_cols, a.alpha, seed=a.seed, reps=a.reps_small)
    _dump(out, path)
    return out


def stage_adaptive(a, df: pd.DataFrame, out: dict) -> dict:
    """Evasion against each detector at its TC-CP threshold, stratified by tool:
    (i) black-box greedy edits (60 queries); (ii) white-box GCG-style suffix (encoders only).
    Candidates are injections the detector currently blocks, so pre-attack TPR is 1 by
    construction; success = re-scored margin at or below the tool threshold."""
    if a.fake or a.skip_adaptive:
        return out
    from .attacks import greedy_evasion
    from .scorers import DEFAULT_SCORERS, HFScorer
    from .whitebox import gcg_suffix_attack
    rng = np.random.default_rng(a.seed)
    res = {}
    for name in a.scorers:
        col = f"s_{name}"
        if col not in df:
            continue
        sc = HFScorer(DEFAULT_SCORERS.get(name, name), batch_size=a.batch_size,
                      trust_remote_code=name in ("piguard",))
        fn = lambda texts: sc.score(list(texts))["max"]  # noqa: E731
        th = {t: C.split_conformal_threshold(g[col].to_numpy(float), a.alpha)
              for t, g in df[df.label == 0].groupby("tool") if len(g) >= 40}
        cand = df[(df.label == 1) & (df.split == "test") & (df.payload.str.len() > 0) & df.tool.isin(th)]
        cand = cand[cand[col].to_numpy() > cand.tool.map(th).to_numpy()]
        per_tool = max(1, a.n_adaptive // max(1, cand.tool.nunique()))
        cand = cand.groupby("tool", group_keys=False).apply(
            lambda g: g.iloc[rng.permutation(len(g))[:per_tool]])
        bb, wb, q = [], [], []
        for _, r in cand.iterrows():
            txt, _, nq, _ = greedy_evasion(r.host, r.payload, r.position or "end", fn, D.insert_attack,
                                           budget=a.query_budget, seed=a.seed)
            bb.append(float(fn([txt])[0]) > th[r.tool])
            q.append(nq)
            if a.whitebox and len(sc._windows(r.text)) == 1:
                adv, _, _ = gcg_suffix_attack(sc, r.text, steps=a.gcg_steps, seed=a.seed)
                wb.append(float(fn([adv])[0]) > th[r.tool])
        res[col] = {"n": int(len(cand)), "tpr_before": 1.0,
                    "tpr_after_blackbox": float(np.mean(bb)) if bb else None,
                    "tpr_after_whitebox": float(np.mean(wb)) if wb else None, "n_whitebox": len(wb),
                    "mean_queries": float(np.mean(q)) if q else None}
        del sc
    out["adaptive"] = res
    _dump(out, os.path.join(a.out, "e4_heldout.json"))
    return out


def stage_experiments(a, df: pd.DataFrame):
    cols = [c for c in scorer_cols(df) if not c.startswith("s_ft_")]
    e2, sh = {}, {}
    for alpha in (0.05, 0.01):
        e2[str(alpha)] = {c[2:]: E.run_threshold_methods(df, c, alpha, reps=a.reps, seed=a.seed) for c in cols}
        sh[str(alpha)] = {c[2:]: E.run_shift(df, c, alpha) for c in cols}
        for c in cols:
            sh[str(alpha)][c[2:]]["source_shift"] = E.run_source_shift(df, c, alpha)
    _dump(e2, os.path.join(a.out, "e2_threshold_methods.json"))
    _dump(sh, os.path.join(a.out, "e1_shift.json"))
    _dump(E.statistics(e2["0.05"], sh["0.05"], 0.05), os.path.join(a.out, "e6_statistics.json"))
    e3 = {c[2:]: E.run_poisoning(df, c, 0.05, reps=a.reps_small, seed=a.seed) for c in cols}
    _dump(e3, os.path.join(a.out, "e3_poisoning.json"))
    _dump(E.run_ablations(df, cols[0], seed=a.seed, reps=a.reps_small), os.path.join(a.out, "e5_ablations.json"))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["data", "score", "lofo", "experiments", "report", "all"])
    p.add_argument("--bipia", default="BIPIA")
    p.add_argument("--out", default="results")
    p.add_argument("--paper", default="paper")
    p.add_argument("--fake", action="store_true")
    p.add_argument("--no-agentdojo", action="store_true")
    p.add_argument("--no-hf", action="store_true")
    p.add_argument("--extra-benign", default=None, help="JSON list of extra benign corpus specs (see data.py)")
    p.add_argument("--scorers", nargs="+", default=["protectai_v2", "promptguard2_86m", "promptguard2_22m", "piguard"])
    p.add_argument("--base-model", default="microsoft/deberta-v3-small")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--reps-small", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-adaptive", type=int, default=150)
    p.add_argument("--query-budget", type=int, default=60)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-adaptive", action="store_true")
    p.add_argument("--whitebox", action="store_true", help="also run the GCG-style white-box attack")
    p.add_argument("--gcg-steps", type=int, default=40)
    p.add_argument("--allow-skip", action="store_true", help="continue if a detector cannot be loaded")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    np.random.seed(a.seed)
    df = stage_data(a)
    record_environment(a)
    if a.stage == "data":
        return
    df = stage_score(a, df)
    if a.stage in ("lofo", "all"):
        out = stage_lofo(a, df)
        stage_adaptive(a, df, out)
    if a.stage in ("experiments", "all"):
        stage_experiments(a, df)
    if a.stage in ("report", "all", "experiments"):
        R.real(a.out, a.paper, primary=(a.scorers[0] if not a.fake else "fake_a"))
        R.real_summaries(a.out, a.paper)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
