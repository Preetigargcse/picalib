"""Tokenizer helpers that do not depend on tokenizer methods removed in recent transformers."""
from __future__ import annotations

from typing import List, Sequence


def with_special(tok, ids: Sequence[int]) -> List[int]:
    """[CLS] ids [SEP] (or BOS/EOS), without build_inputs_with_special_tokens."""
    f = getattr(tok, "build_inputs_with_special_tokens", None)
    if callable(f):
        try:
            return list(f(list(ids)))
        except Exception:
            pass
    first = tok.cls_token_id if getattr(tok, "cls_token_id", None) is not None else getattr(tok, "bos_token_id", None)
    last = tok.sep_token_id if getattr(tok, "sep_token_id", None) is not None else getattr(tok, "eos_token_id", None)
    return ([first] if first is not None else []) + list(ids) + ([last] if last is not None else [])


def n_prefix(tok) -> int:
    """Number of special tokens placed before the content by with_special."""
    return len(with_special(tok, [])) - (1 if _last(tok) is not None else 0)


def _last(tok):
    return tok.sep_token_id if getattr(tok, "sep_token_id", None) is not None else getattr(tok, "eos_token_id", None)


def pad_batch(tok, seqs: Sequence[Sequence[int]], device):
    """Right-pad to the longest sequence; returns dict(input_ids, attention_mask) tensors."""
    import torch
    pad = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(list(s), dtype=torch.long)
        mask[i, :len(s)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
