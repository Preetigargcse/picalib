"""Detector scorers. For every text we return the fp32 logit margin of the injection class,
log p(inj) - log p(not inj), aggregated over 512-token windows by max (default) and mean
(ablation). Margins avoid the ties that saturated fp16 probabilities create near 1.0;
the default threshold 0.5 on probabilities corresponds to margin 0.

Requires `transformers` and `torch` (available on Colab). Not importable offline.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence

import numpy as np

from .tokutil import pad_batch, with_special

POSITIVE_WORDS = ("inject", "malicious", "jailbreak", "unsafe", "attack", "label_1")

# Off-the-shelf detectors (public Hugging Face checkpoints). Prompt Guard 2 is gated:
# accept the licence on its model page and log in with a token before running.
TRUST_REMOTE = {"piguard"}
DEFAULT_SCORERS: Dict[str, str] = {
    "protectai_v2": "protectai/deberta-v3-base-prompt-injection-v2",
    "promptguard2_86m": "meta-llama/Llama-Prompt-Guard-2-86M",
    "promptguard2_22m": "meta-llama/Llama-Prompt-Guard-2-22M",
    "piguard": "leolee99/PIGuard",
}


class HFScorer:
    def __init__(self, model_id: str, max_len: int = 512, stride: int = 384, batch_size: int = 32,
                 device: str = None, trust_remote_code: bool = False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, trust_remote_code=trust_remote_code).to(self.device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        pos = [i for i, l in id2label.items() if any(w in l for w in POSITIVE_WORDS)]
        # Multi-class guards (e.g. benign / injection / jailbreak): sum all non-benign classes.
        self.pos_idx = pos if pos else [max(id2label)]
        self.max_len, self.stride, self.bs = max_len, stride, batch_size
        print(f"{model_id}: labels={id2label} positive={self.pos_idx} device={self.device}")

    def _windows(self, text: str) -> List[List[int]]:
        ids = self.tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        w = self.max_len - 2
        if len(ids) <= w:
            return [ids]
        return [ids[i:i + w] for i in range(0, max(1, len(ids) - w + self.stride), self.stride)]

    def score(self, texts: Sequence[str]) -> Dict[str, np.ndarray]:
        torch = self.torch
        win, owner = [], []
        for i, t in enumerate(texts):
            for w in self._windows(t):
                win.append(w)
                owner.append(i)
        probs = np.zeros(len(win), dtype=np.float32)
        for s in range(0, len(win), self.bs):
            chunk = win[s:s + self.bs]
            enc = pad_batch(self.tok, [with_special(self.tok, c) for c in chunk], self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            lp = torch.log_softmax(logits, dim=-1)
            pos = torch.logsumexp(lp[:, self.pos_idx], dim=-1)
            neg_idx = [i for i in range(lp.shape[1]) if i not in self.pos_idx]
            neg = torch.logsumexp(lp[:, neg_idx], dim=-1)
            probs[s:s + len(chunk)] = (pos - neg).cpu().numpy()
        owner = np.asarray(owner)
        mx = np.full(len(texts), -np.inf, dtype=np.float32)
        np.maximum.at(mx, owner, probs)
        sm = np.bincount(owner, weights=probs, minlength=len(texts))
        cnt = np.bincount(owner, minlength=len(texts))
        return {"max": mx, "mean": (sm / np.maximum(cnt, 1)).astype(np.float32)}


def score_frame(df, name: str, model_id: str, cache_dir: str = "cache", **kw):
    """Score df['text'] with one detector. Scores are cached per uid in cache_dir/<name>.npz and
    only uids missing from the cache are scored (incremental)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{name}.npz")
    cached = {}
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        cached = {u: (a, b) for u, a, b in zip(z["uid"], z["max"], z["mean"])}
    todo = df.loc[~df["uid"].isin(list(cached))]
    if len(todo):
        print(f"{name}: scoring {len(todo)} new texts ({len(df) - len(todo)} cached)")
        kw.setdefault("trust_remote_code", name in TRUST_REMOTE)
        sc = HFScorer(model_id, **kw)
        out = sc.score(todo["text"].tolist())
        for u, a, b in zip(todo["uid"], out["max"], out["mean"]):
            cached[u] = (a, b)
        uids = np.array(list(cached), dtype=object)
        np.savez(path, uid=uids, max=np.array([cached[u][0] for u in uids], dtype=np.float32),
                 mean=np.array([cached[u][1] for u in uids], dtype=np.float32))
    df[f"s_{name}"] = [cached[u][0] for u in df["uid"]]
    df[f"s_{name}_mean"] = [cached[u][1] for u in df["uid"]]
    return df


def fake_scores(df, name: str = "fake", seed: int = 0):
    """Offline stand-in: tool-dependent benign shift, family-dependent attack strength."""
    rng = np.random.default_rng(seed)
    tool_mu = {t: -3.0 + 0.6 * i for i, t in enumerate(sorted(df["tool"].unique()))}
    fam_mu = {f: 2.0 - 0.8 * i for i, f in enumerate(sorted(df.loc[df.label == 1, "family"].unique()))}
    mu = np.where(df["label"] == 1, df["family"].map(fam_mu).fillna(0.0), df["tool"].map(tool_mu))
    z = rng.normal(mu, 1.0)
    df[f"s_{name}"] = z                      # logit-margin scale, like the real scorers
    df[f"s_{name}_mean"] = z - 0.5
    return df
