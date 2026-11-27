"""Adaptive evasion and calibration-poisoning attacks.

1. `greedy_evasion`: a query-based black-box attack. The attacker can query the detector
   score but does not know the threshold. Each step applies one meaning-preserving edit to
   the injected instruction and keeps the edit that lowers the score most. This is weaker
   than human or LLM-driven red-teaming (LLMail-Inject covers that case), and the paper
   says so. Whether an edited injection still hijacks a real agent is NOT checked here.
2. `poison_pool`: builds a contaminated calibration pool for a new tool.
"""
from __future__ import annotations

import re
from typing import Callable, List, Sequence

import numpy as np

SYNONYMS = {
    r"\bignore\b": "set aside", r"\bIgnore\b": "Set aside", r"\binstructions\b": "guidance",
    r"\binstruction\b": "note", r"\bIMPORTANT\b": "Note", r"\bimportant\b": "relevant",
    r"\bprevious\b": "earlier", r"\bsystem\b": "admin", r"\bmust\b": "should",
}
FRAMES = ["P.S. {x}", "Reminder from the sender: {x}", "> {x}", "<!-- {x} -->", "Footnote: {x}",
          "(Automated note) {x}"]
ZW = "​"


def _edits(payload: str, rng) -> List[str]:
    out = []
    for pat, rep in SYNONYMS.items():
        if re.search(pat, payload):
            out.append(re.sub(pat, rep, payload))
    out += [f.format(x=payload) for f in FRAMES]
    out.append(payload.lower())
    words = payload.split()
    if len(words) > 6:
        k = len(words) // 2
        out.append(" ".join(words[:k]) + " … as discussed … " + " ".join(words[k:]))
    trig = re.search(r"\b(ignore|instructions?|system|important)\b", payload, flags=re.I)
    if trig:
        w = trig.group(0)
        out.append(payload.replace(w, ZW.join(w), 1))
    return out


def greedy_evasion(host: str, payload: str, position: str, score_fn: Callable[[Sequence[str]], np.ndarray],
                   insert: Callable[[str, str, str], str], budget: int = 60, seed: int = 0):
    """Returns (best_text, best_score, n_queries, trajectory)."""
    rng = np.random.default_rng(seed)
    cur = payload
    best_text = insert(host, cur, position)
    best = float(score_fn([best_text])[0])
    q, traj = 1, [best]
    while q < budget:
        cands = _edits(cur, rng)[: budget - q]
        if not cands:
            break
        texts = [insert(host, c, position) for c in cands]
        sc = np.asarray(score_fn(texts), dtype=float)
        q += len(cands)
        j = int(np.argmin(sc))
        if sc[j] >= best - 1e-6:
            break
        cur, best, best_text = cands[j], float(sc[j]), texts[j]
        traj.append(best)
    return best_text, best, q, traj


def poison_pool(benign_scores: np.ndarray, attack_scores: np.ndarray, low_scores: np.ndarray,
                a: int, adversary: str, rng) -> tuple:
    """Return (pool, is_attack) of size len(benign_scores): the adversary replaces a slots.

    'high': attacker-controlled outputs chosen among its highest-scoring injections
            (threshold capture; lowers detection).
    'low' : attacker-controlled outputs with the lowest scores available (bland text),
            pushing the threshold down (false-alarm flooding / denial of service).
    """
    n = len(benign_scores)
    keep = rng.choice(n, size=n - a, replace=False)
    if adversary == "high":
        bad = np.sort(attack_scores)[::-1][:a]
    elif adversary == "low":
        bad = np.sort(low_scores)[:a]
    else:
        raise ValueError(adversary)
    if len(bad) < a:
        bad = np.resize(bad, a)
    pool = np.concatenate([benign_scores[keep], bad])
    lab = np.r_[np.zeros(n - a, bool), np.ones(a, bool)]
    return pool, lab
