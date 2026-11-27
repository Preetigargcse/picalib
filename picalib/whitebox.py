"""White-box evasion against an encoder detector (GCG-style greedy coordinate search).

The attacker appends k adversarial tokens after the injected instruction and, for `steps`
iterations, (1) computes the gradient of the injection margin w.r.t. the one-hot suffix,
(2) takes the top-k candidate tokens per position, (3) evaluates `batch` random single-token
swaps and keeps the best. This follows the coordinate-gradient idea of GCG (Zou et al., 2023)
applied to the *detector* rather than the target LLM. Requires torch; GPU recommended.
Run on texts that fit in one window (the attack edits only that window).
"""
from __future__ import annotations

from typing import List

import numpy as np

from .tokutil import n_prefix, pad_batch, with_special


def gcg_suffix_attack(scorer, text: str, n_tokens: int = 10, steps: int = 40, topk: int = 64,
                      batch: int = 64, seed: int = 0):
    """scorer: an HFScorer (uses .model, .tok, .pos_idx, .device). Returns (adv_text, margin, history)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, tok = scorer.model, scorer.tok
    emb = model.get_input_embeddings().weight                    # (V, d)
    V = emb.shape[0]
    special = set(tok.all_special_ids)
    allowed = torch.tensor([i for i in range(V) if i not in special], device=scorer.device)
    base = tok(text, add_special_tokens=False, truncation=True, max_length=scorer.max_len - 2 - n_tokens)["input_ids"]
    init = tok(" !" * n_tokens, add_special_tokens=False)["input_ids"][:n_tokens]
    init = init + [init[-1]] * (n_tokens - len(init))
    suffix = torch.tensor(init, device=scorer.device)
    pos_idx = scorer.pos_idx

    def margins(ids_batch: torch.Tensor) -> torch.Tensor:
        enc = pad_batch(tok, [with_special(tok, base + s.tolist()) for s in ids_batch], scorer.device)
        with torch.no_grad():
            lp = torch.log_softmax(model(**enc).logits.float(), -1)
        neg = [i for i in range(lp.shape[1]) if i not in pos_idx]
        return torch.logsumexp(lp[:, pos_idx], -1) - torch.logsumexp(lp[:, neg], -1)

    best = float(margins(suffix[None])[0])
    hist = [best]
    for _ in range(steps):
        ids = torch.tensor(with_special(tok, base + suffix.tolist()), device=scorer.device)
        start = n_prefix(tok) + len(base)
        one_hot = torch.zeros(n_tokens, V, device=scorer.device, dtype=emb.dtype)
        one_hot[torch.arange(n_tokens), suffix] = 1.0
        one_hot.requires_grad_(True)
        e = model.get_input_embeddings()(ids[None]).detach()
        e = torch.cat([e[:, :start], (one_hot @ emb)[None], e[:, start + n_tokens:]], dim=1)
        lp = torch.log_softmax(model(inputs_embeds=e, attention_mask=torch.ones_like(ids[None])).logits.float(), -1)
        neg = [i for i in range(lp.shape[1]) if i not in pos_idx]
        loss = (torch.logsumexp(lp[:, pos_idx], -1) - torch.logsumexp(lp[:, neg], -1)).sum()
        loss.backward()
        grad = one_hot.grad[:, allowed]
        cand = allowed[(-grad).topk(topk, dim=1).indices]         # tokens that most decrease the margin
        trials = suffix.repeat(batch, 1)
        pos = torch.tensor(rng.integers(0, n_tokens, batch), device=scorer.device)
        pick = cand[pos, torch.tensor(rng.integers(0, topk, batch), device=scorer.device)]
        trials[torch.arange(batch), pos] = pick
        m = margins(trials)
        j = int(torch.argmin(m))
        if float(m[j]) < best:
            best, suffix = float(m[j]), trials[j].clone()
        hist.append(best)
        model.zero_grad(set_to_none=True)
    adv = tok.decode(base + suffix.tolist(), skip_special_tokens=True)
    return adv, best, hist
