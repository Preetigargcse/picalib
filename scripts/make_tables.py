"""Rebuild every real-data table and figure of the paper from the released result files
(results/colab_run2/*.json), and the simulation ones from results/synthetic.json. CPU only, no data download."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from picalib import report as R

RES, PAPER = "results/colab_run2", "paper"
R.synthetic("results/synthetic.json", PAPER)
R.real(RES, PAPER, primary="protectai_v2")
R.real_summaries(RES, PAPER)
e3 = json.load(open(os.path.join(RES, "e3_poisoning.json")))
R._poison_figure(e3["piguard"]["summary"], e3["piguard"]["alpha"], os.path.join(PAPER, "figures", "real_poisoning.pdf"))
print("tables and figures written to", PAPER)
