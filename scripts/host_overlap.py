"""Host-overlap check (paper, Sec. 4): do injected copies built on calibration-half host texts get
detected differently from copies built on test-half hosts? Uses results/colab_run2/scores_compact.csv.gz
(scores only, no text). TC-CP threshold from the tool's benign calibration half, alpha = 0.05;
two-sided Fisher exact test per tool x detector, Holm-corrected over the 16 pairs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from scipy.stats import fisher_exact
from picalib import conformal as C, metrics as M

df = pd.read_csv("results/colab_run2/scores_compact.csv.gz")
rows = []
for t in ["code:csn", "email:aeslc", "news:ccnews", "reviews:yelp"]:
    for d in ["protectai_v2", "promptguard2_86m", "promptguard2_22m", "piguard"]:
        c = "s_" + d
        tau = C.split_conformal_threshold(df[(df.tool == t) & (df.label == 0) & (df.split == "train")][c].to_numpy(float), 0.05)
        at = df[(df.tool == t) & (df.label == 1)]
        a, b = at[at.host_split == "train"][c] > tau, at[at.host_split == "test"][c] > tau
        p = fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1]
        rows.append((t, d, 100 * a.mean(), 100 * b.mean(), p))
r = pd.DataFrame(rows, columns=["tool", "detector", "tpr_cal_hosts", "tpr_test_hosts", "p"])
r["p_holm"] = M.holm(r.p.tolist())
print(r.round(3).to_string(index=False))
print("max |difference| (points):", round((r.tpr_cal_hosts - r.tpr_test_hosts).abs().max(), 1))
