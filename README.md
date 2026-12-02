# trial-pos: will this Phase 2 cancer drug reach Phase 3?

AIPI 520 Project 2, Team 5 (Nicholas Wang, Mihir Kosuri, Daniel Yaari).

Given a finished Phase 2 (or Phase 1/2) oncology drug trial, the model outputs the probability that a new drug
in it reaches a Phase 3 or Phase 2/3 trial for an overlapping cancer within 7 years of the Phase 2 start. It uses
only what is known when the trial starts: the trial's design, plus the track record of its sponsor, drug and
cancer type before that date.

## Results (frozen run, `results/`)

Data: ClinicalTrials.gov API v2 snapshot, 183,052 interventional Phase 1–3 trials → 13,171 Phase 2 oncology drug
trials → 6,000 labeled (13.6% advanced). Train on trials that started in 2012 or earlier (4,420, 14.5% advanced),
test on 2013–2019 (1,580, 10.9% advanced).

| Model (test, 2013–2019) | PR-AUC | ROC-AUC | Brier |
| --- | --- | --- | --- |
| Base rate (no model) | 0.109 | 0.50 | 0.099 |
| Phase only | 0.113 | 0.52 | 0.099 |
| Logistic regression | 0.245 | 0.70 | 0.092 |
| Gradient boosting | 0.244 | 0.72 | 0.095 |
| **Random forest** (best by training CV) | **0.271** | **0.73** | **0.092** |

- PR-AUC is the headline because few trials advance; a model with no signal scores the test success rate (0.109).
  The random forest is about 2.5× better than that (bootstrap 95% interval 0.22–0.34). The three models are within
  each other's uncertainty.
- Among the 10% of test trials it ranks highest, 30% advanced, against 10.9% overall.
- History features (sponsor, drug and cancer-type track record) raise random-forest PR-AUC from 0.21 to 0.27.
- The success rate drifts down over time, so the probabilities run a little high on the test years.
- Details, ablations and limitations: `results/` and the notebook's outputs.

## Layout

```
src/trialpos/
  data.py       ClinicalTrials.gov API v2 download (resumable), JSON/XML parsing, load_trials() cache
  labels.py     cohort(), progression_labels() (the Phase 2 -> 3 label), label_report();
                cto_labels(), agreement(), handcheck_sample() (label checks);
                Daniel's heuristic_labels(), labels_from_top(), attach_labels() (first all-phase run)
  features.py   build_features() (start-time features only), encode()
  history.py    history_features(): sponsor / drug / cancer-type track record before each trial started
  split.py      make_split(): temporal or random split, history features, train-only encoding and scaling
  models.py     model_specs(), run_models() (GridSearchCV on PR-AUC), calibrate()
  evaluate.py   PR-AUC / ROC-AUC / Brier, PR, ROC and calibration plots, leakage audit, SHAP,
                error analysis, save_results()
  explore.py    PCA + k-means
  synthetic.py  fake trials for smoke tests only
notebooks/
  run_pipeline.ipynb                           end-to-end runner, with the outputs of the frozen run
  reference/trial_success_prediction_v4.ipynb  Daniel's original all-phase notebook
scripts/build_labels.py   builds cohort_labels.parquet, history_features.parquet and label_report/
results/                  tables, test predictions, run config and figures from the frozen run
tests/                    synthetic smoke test, labeling rules, history features and label checks
```

## Data

Data never goes in git. It lives in the shared Google Drive folder `trial_work/`:

| File | What |
| --- | --- |
| `api_studies.jsonl.gz`, `api_studies.part*.jsonl.gz` | Raw API download (interventional Phase 1–3) |
| `trials_api.pkl` | Daniel's parsed table (do not overwrite) |
| `trials_api_v2.pkl` | Parsed table from this repo; adds MeSH ancestors and primary completion date |
| `cohort_labels.parquet` | Phase 2 oncology cohort with progression labels |
| `history_features.parquet` | `nctid` + sponsor, drug and cancer-type history counts |
| `label_report/` | Funnel, base rate by year, agreement with heuristic and CTO labels, spot-check and hand-check sheets |

Add the shared folder to your own Drive with **Add shortcut to My Drive** so Colab sees it at
`/content/drive/MyDrive/trial_work`. Never delete or overwrite files in that folder.

## Reproducing the results

1. **Labels** (once per data snapshot):
   ```bash
   # Colab, after mounting Drive:
   !python scripts/build_labels.py --work-dir /content/drive/MyDrive/trial_work
   ```
   Parses the raw download into `trials_api_v2.pkl` on first use, then writes the labels, history features and
   `label_report/`. The 7-year window ends on the snapshot date (taken from the download files; `--as-of` to
   override). It downloads CTO's Phase 2 labels from Hugging Face for comparison (`--no-cto` to skip).
2. **Models:** open `notebooks/run_pipeline.ipynb` in Colab, keep the default config (`LABELS = "progression"`,
   `TEST_START_YEAR = 2013`), and Runtime → Run all. The last cell saves every table and figure and downloads them as
   a zip for `results/`.

**Tests** (about 5 seconds, synthetic data):

```bash
pip install -r requirements.txt
python -m pytest tests          # or run each file in tests/ with python
```

## How the label works

A Phase 2 trial is labeled only if it tests at least one *new* drug (one that wasn't already in an earlier oncology
Phase 3 or Phase 2/3). It is positive if any new drug appears in a Phase 3 or Phase 2/3 trial that starts after it, within
7 years, for a cancer that shares a specific MeSH term. Only trials that started at least 7 years before the
snapshot are included, so every trial had the full window. Drug names are normalized and merged with aliases
learned from single-drug trials (`label_report/drug_aliases.csv`).

Known label noise: procedures or regimen abbreviations occasionally counted as drugs, a few non-cancer trials
passing the oncology filter, and Phase 3 trials planned in parallel with the Phase 2. Agreement with CTO's
automated Phase 2 → 3 links is 74% (kappa 0.20).

## Label versions

- **v1 (frozen):** the labels behind `results/`. Files at the top of `trial_work/`; code on `main` at commit
  f33fa69.
- **v2 (cleaned, after a 40-trial hand-check):** stricter drug names (route and timing words, cell procedures,
  drug classes), a stricter cancer filter (Neoplasms reached only through Cysts doesn't count), organ-system terms
  no longer count as the same cancer, and supportive-care trials and trials started before 2000 are left out.
  `build_labels.py` writes these to `trial_work/labels_v2/`, together with a comparison to v1
  (`label_report/v1_vs_this_*.csv`). In the notebook, set `LABEL_DIR = "labels_v2"` to model on them; results are
  saved to a separate folder.

## Working rules

- One branch and one PR per task; squash-merge into `main`.
- `git pull` before each session.
- Clear notebook outputs before committing (except the frozen run of `run_pipeline.ipynb`).
- If you change a function signature or file columns other code uses, say so in the PR.
