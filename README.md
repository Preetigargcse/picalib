# picalib — per-tool, poisoning-robust false-alarm calibration for prompt-injection detectors

Code and results for *Per-Tool False-Alarm Control for Prompt-Injection Detectors in LLM Agents, and Its Limits
under Calibration Poisoning* (P. Garg, M. Gautam, P. Ranjan; submitted to *Computers & Security*).
Repository: https://github.com/preetigargcse/picalib

```
git clone https://github.com/preetigargcse/picalib.git && cd picalib
pip install -r requirements.txt && python -m pytest -q tests
python scripts/host_overlap.py                      # CPU, seconds
python scripts/make_tables.py                       # rebuild all tables and figures from the result files
```

Code for the manuscript *"Per-Tool False-Alarm Guarantees for Prompt-Injection Detectors in LLM Agents, and Their Limits under Calibration Poisoning"* (target: Computers & Security).

## What is here

| Path | Contents |
|---|---|
| `picalib/conformal.py` | The method: TC-CP, TC-PAC, PR-CP, audited PR-CP, `max_tolerable_poison` (A_max) |
| `picalib/simulate.py` | Synthetic study validating Prop. 1 and Thms 1–3 (runs offline in ~25 s) |
| `picalib/data.py` | Loaders: BIPIA, AgentDojo, NotInject, deepset/prompt-injections, LLMail-Inject |
| `picalib/scorers.py` | Hugging Face detectors (ProtectAI v2, Prompt Guard 2 86M/22M, PIGuard), windowed scoring |
| `picalib/train.py` | Leave-family-out fine-tuning of DeBERTa-v3-small |
| `picalib/attacks.py` | Black-box evasion attack; calibration poisoning |
| `picalib/whitebox.py` | White-box GCG-style suffix attack on encoder detectors (GPU) |
| `picalib/experiments.py` | E1–E5 and statistical tests |
| `picalib/report.py` | Writes every LaTeX table and PDF figure from the result JSON files |
| `picalib/run.py` | Pipeline CLI (`--fake` runs an offline smoke test) |
| `notebooks/picalib_colab.ipynb` | One-click Colab runner for all real-data experiments |
| `paper/` | Manuscript (`main.tex`, elsarticle), `refs.bib`, `highlights.tex`, generated `tables/`, `figures/` |
| `tests/` | Unit tests, including Monte Carlo checks of the theorems |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                                   # 11 tests
python -c "from picalib.simulate import run_all; run_all('results/synthetic.json')"
python -m picalib.run --stage all --fake --out results_fake --paper paper_fake   # offline smoke test
```

Real data (GPU): open `notebooks/picalib_colab.ipynb` in Colab and run all cells. It downloads BIPIA, AgentDojo and the Hugging Face datasets, scores them, trains the leave-family-out detectors, runs every experiment and writes `tables/` and `figures/` for the paper. Prompt Guard 2 is gated on Hugging Face; accept its licence first or it is skipped.

## Honesty rules built into the pipeline

* No table in `paper/tables/` is written by hand. Missing results produce a visible "Pending" row.
* Text that depends on real-data results is marked `\pending{...}` (red) in `main.tex`.
* Loaders print what they found; check the printout of the data stage before trusting later stages.

## Compiling the paper

Upload the `paper/` folder to Overleaf (it provides `elsarticle.cls` and `elsarticle-num-names.bst`) and compile `main.tex` with pdfLaTeX + BibTeX.

## Revision notes (independent review, round 1)

The first draft was reviewed by an independent rejection-oriented reviewer. Changes made in response:
novelty claims narrowed and poisoning-CP literature added; Theorem 3 presented as the quantile breakdown point
specialised to gating, with a corollary that PR-CP never enlarges the capture-free range; audit evasion and a
noisy auditor added; capped-transfer baseline added; a non-exchangeable train-to-test and cross-source test
added (E1); systematic-violation metric and tools-as-blocks statistics; worst-tool TPR (threshold shopping);
TPR on test-split attacks only; families folded over train-split families with a payload-overlap audit;
fp32 logit-margin scores; white-box evasion; PAC minimum sample size; exact rational rank arithmetic; stronger tests.

Untested here (no GPU or network in the authoring environment): `scorers.py`, `train.py`, `whitebox.py` and the
real-data loaders in `data.py`. They are exercised for the first time in the Colab run; check the printed
outputs of each stage.

## Run 2 (reported results)
Results in `results/colab_run2/` come from `notebooks/picalib_colab_run2.ipynb` with the default extra corpora
(`--extra-benign default`: AESLC, CodeSearchNet-Python, Yelp, CC-News; WikiTableQuestions could not be loaded).
Fixes since v3: `train.py` casts the model to fp32 before mixed-precision training; `run_shift` uses only tools with a
native benchmark split. The evasion attacks (`--whitebox`, black-box edits) were not part of the reported run.

## Host-overlap check
`python scripts/host_overlap.py` reproduces the check in Sec. 4 (detection of injected copies built on
calibration-half vs test-half host texts) from `results/colab_run2/scores_compact.csv.gz` (detector scores and
metadata only; no dataset text).
