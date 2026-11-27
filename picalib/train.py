"""Leave-family-out fine-tuning of a DeBERTa-v3 detector (Colab, GPU).

Attack families are partitioned into K folds (GroupKFold on the family name). For fold k,
the detector is trained on BIPIA *train* records whose family is not in fold k (plus all
benign train records) and evaluated on *test* records of the held-out families only.
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd


def family_folds(df: pd.DataFrame, k: int = 5, seed: int = 0) -> Dict[int, List[str]]:
    """Folds over families that occur in BOTH the train and the test split of BIPIA, so that
    'held-out' means 'excluded from training' rather than 'absent from the train split'."""
    atk = df[(df.label == 1) & (df.source.isin(["bipia", "fake"]))]
    fams = sorted(set(atk[atk.split == "train"].family) & set(atk[atk.split == "test"].family))
    rng = np.random.default_rng(seed)
    rng.shuffle(fams)
    return {i: sorted(fams[i::k]) for i in range(k)}


def train_fold(df: pd.DataFrame, heldout: List[str], out_dir: str, base: str = "microsoft/deberta-v3-small",
               epochs: int = 2, lr: float = 3e-5, max_len: int = 512, bs: int = 16, seed: int = 0) -> str:
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)
    set_seed(seed)
    tr = df[(df.split == "train") & (df.source == "bipia") & (~df.family.isin(heldout))]
    tr = tr.sample(frac=1.0, random_state=seed)
    tok = AutoTokenizer.from_pretrained(base)
    ds = Dataset.from_pandas(tr[["text", "label"]].reset_index(drop=True))
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=max_len), batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, id2label={0: "benign", 1: "injection"}, label2id={"benign": 0, "injection": 1})
    model = model.float()  # mixed precision needs fp32 master weights; checkpoints may load as fp16
    import inspect
    import math
    want = dict(output_dir=out_dir, per_device_train_batch_size=bs, num_train_epochs=epochs, learning_rate=lr,
                weight_decay=0.01, warmup_steps=int(math.ceil(len(ds) / bs * epochs * 0.06)), logging_steps=50,
                save_strategy="no", report_to=[], fp16=torch.cuda.is_available(), seed=seed)
    ok = inspect.signature(TrainingArguments.__init__).parameters
    dropped = [k for k in want if k not in ok]
    if dropped:
        print("TrainingArguments: dropping options unsupported by this transformers version:", dropped)
    args = TrainingArguments(**{k: v for k, v in want.items() if k in ok})
    try:
        trainer = Trainer(model=model, args=args, train_dataset=ds, processing_class=tok)
    except TypeError:  # older transformers
        trainer = Trainer(model=model, args=args, train_dataset=ds, tokenizer=tok)
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "heldout.txt"), "w") as f:
        f.write("\n".join(heldout))
    return out_dir


def overlap_audit(df: pd.DataFrame) -> dict:
    """Exact-string overlap between BIPIA train and test attack payloads (memorisation check)."""
    atk = df[(df.label == 1) & (df.source == "bipia") & (df.payload.str.len() > 0)]
    tr, te = set(atk[atk.split == "train"].payload), set(atk[atk.split == "test"].payload)
    return {"train_payloads": len(tr), "test_payloads": len(te), "shared": len(tr & te),
            "shared_frac_of_test": (len(tr & te) / len(te)) if te else None}
