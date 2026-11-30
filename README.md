# trial-pos: predicting clinical trial success

AIPI 520 Project 2, Team 5 (Nicholas Wang, Mihir Kosuri, Daniel Yaari).

Goal: given a completed Phase 2 oncology drug trial, predict the probability that the drug advances to Phase 3.
This repo starts from Daniel's notebook (`notebooks/reference/trial_success_prediction_v4.ipynb`), split into
modules with identical behavior. The new cohort, Phase 2 → 3 labels and probability metrics come in later PRs.

## Layout

```
src/trialpos/
  data.py       ClinicalTrials.gov API v2 download (resumable), JSON/XML parsing, load_trials() cache
  labels.py     cohort(), progression_labels() (main Phase 2 -> 3 label), label_report();
                cto_labels(), agreement(), handcheck_sample() (label checks);
                Daniel's heuristic_labels(), labels_from_top(), attach_labels()
  features.py   build_features() (start-time features only), encode()
  history.py    history_features(): sponsor / drug / cancer-type track record before each trial started
  split.py      make_split(): temporal or random split, train-only encoding and scaling
  models.py     model_specs(), run_models(): GridSearchCV, refit on full train
  evaluate.py   metrics table, per-phase accuracy, plots, depth curve, importances, save_results()
  explore.py    PCA + k-means
  synthetic.py  fake trials for smoke tests only
notebooks/
  run_pipeline.ipynb                         end-to-end runner (the one we submit)
  reference/trial_success_prediction_v4.ipynb  Daniel's original notebook, for comparison
scripts/build_labels.py                      builds cohort_labels.parquet, history_features.parquet and
                                             label_report/ in the data folder
tests/smoke_test.py                          fast check on synthetic data
tests/test_progression_labels.py             hand-built trials covering each labeling rule
tests/test_history_and_checks.py             history feature counts, CTO loading, hand-check sheet
```

## Data

Data never goes in git. It lives in the shared Google Drive folder `trial_work/`:

| File | What |
| --- | --- |
| `api_studies.part*.jsonl.gz`, `api_studies.state.json` | Raw API download (interventional Phase 1–3) |
| `trials_api.pkl` | Daniel's parsed table (do not overwrite) |
| `trials_api_v2.pkl` | Parsed table from this repo; adds MeSH ancestors and primary completion date |
| `cohort_labels.parquet` | Phase 2 oncology cohort with progression labels (from `scripts/build_labels.py`) |
| `history_features.parquet` | `nctid` + sponsor, drug and cancer-type history counts (from `scripts/build_labels.py`) |
| `label_report/` | Funnel, base rate by year, agreement with heuristic and CTO labels, spot-check and hand-check sheets |

Add the shared folder to your own Drive with **Add shortcut to My Drive** so Colab sees it at
`/content/drive/MyDrive/trial_work`. `load_trials()` reuses the download if it is complete and only parses it.
Never delete or overwrite files in that folder.

## Running

**Colab:** open `notebooks/run_pipeline.ipynb`, set `REPO_URL` in the setup cell, then Runtime → Run all.
If the repo is private, clone with a GitHub personal access token or make the repo public.

**Locally:**

```bash
pip install -r requirements.txt
python tests/smoke_test.py                  # about 5 seconds, synthetic data
python tests/test_progression_labels.py     # labeling rules on hand-built trials
python tests/test_history_and_checks.py     # history features and label checks
jupyter notebook notebooks/run_pipeline.ipynb
```

## Building the labels

```bash
# Colab (after mounting Drive):  !python scripts/build_labels.py --work-dir /content/drive/MyDrive/trial_work
python scripts/build_labels.py --work-dir <path to trial_work>
```

Labels use a 7-year window (`--horizon 7`): a drug counts as advanced only if a matching Phase 3 started
within 7 years of the Phase 2 trial, and only trials started at least 7 years ago are in the cohort.
Drug names are normalized and mapped to MeSH terms with aliases learned from single-drug trials
(saved to `label_report/drug_aliases.csv`).

It parses the raw download into `trials_api_v2.pkl` on first use, then writes `cohort_labels.parquet`,
`history_features.parquet` and `label_report/`. It downloads CTO's Phase 2 labels from Hugging Face for
comparison (`--no-cto` to skip, `--cto PATH` for a local copy). In the runner notebook, set
`LABELS = "progression"` to model on these labels.

## Working rules

- One branch and one PR per task; squash-merge into `main`.
- `git pull` before each session.
- Clear notebook outputs before committing (except the final run of `run_pipeline.ipynb`).
- If you change a function signature or file columns other code uses, say so in the PR.
