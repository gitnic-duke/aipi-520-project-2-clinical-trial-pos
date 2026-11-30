"""
Labels. Moved from Daniel's notebook, section 2 (unchanged).

Two labeling options (matching the project brief):

1. `labels_from_top`  - join an existing labeled set (TOP benchmark, Fu et al. 2022,
   github.com/futianfan/clinical-trial-outcome-prediction, data/phase_*_{train,valid,test}.csv;
   columns include `nctid` and `label`). CTO (Gao et al., chufangao.github.io/CTOD) works the
   same way if you point it at a CSV with nctid + label columns.

2. `heuristic_labels` - label it yourself from registry fields:
     overall_status, why_stopped, and primary-outcome p-values from posted results.

   Rules (label 1 = success, 0 = failure, NaN = excluded / unknown):
     * Not finished (Recruiting, Active, Not yet recruiting, Unknown status, ...) -> NaN
     * Terminated / Suspended / Withdrawn:
         why_stopped mentions efficacy / futility / safety / toxicity      -> 0
         why_stopped mentions enrollment / accrual / recruitment           -> 0 if count_enrollment_failure else NaN
         why_stopped mentions business / funding / sponsor / strategy      -> NaN (not about the drug)
         anything else / blank                                              -> NaN
     * Completed:
         primary-outcome p-values posted: min p < alpha -> 1, else 0
         no p-values: Phase 1 -> 1 (safety trials rarely test hypotheses)
                      Phase 2/3 -> 1 if mode == "lenient", NaN if mode == "strict"

   Each row also gets `label_reason` so you can audit and report label provenance.
"""

import re

import numpy as np
import pandas as pd

FAILED_STATUSES = {"Terminated", "Suspended", "Withdrawn"}

REASON_PATTERNS = {
    "efficacy": r"efficac|futil|lack of (?:benefit|effect|response)|no (?:benefit|effect)|ineffect|primary endpoint (?:not|was not)|did not meet|interim analysis",
    "safety": r"safety|toxic|adverse|side effect|death|tolerab|risk",
    "enrollment": r"enrol|accru|recruit|participant|patients? (?:availab|identif)|slow",
    "business": r"business|fund|sponsor|strateg|commercial|portfolio|company|financ|priorit|acqui|merger|budget|resource",
}


def classify_why_stopped(text: str) -> str:
    t = (text or "").lower()
    if not t:
        return "blank"
    # order matters: efficacy/safety beat enrollment beat business
    for cat in ("efficacy", "safety", "enrollment", "business"):
        if re.search(REASON_PATTERNS[cat], t):
            return cat
    return "other"


def heuristic_labels(df: pd.DataFrame, mode: str = "strict", alpha: float = 0.05,
                     count_enrollment_failure: bool = True) -> pd.DataFrame:
    labels, reasons = [], []
    for status, why, pvals, phase in zip(df["overall_status"], df["why_stopped"],
                                         df["primary_pvalues"], df["phase"]):
        if status in FAILED_STATUSES:
            cat = classify_why_stopped(why)
            if cat in ("efficacy", "safety"):
                labels.append(0); reasons.append(f"stopped:{cat}")
            elif cat == "enrollment" and count_enrollment_failure:
                labels.append(0); reasons.append("stopped:enrollment")
            else:
                labels.append(np.nan); reasons.append(f"excluded:stopped_{cat}")
        elif status == "Completed":
            if pvals:
                ok = min(pvals) < alpha
                labels.append(int(ok)); reasons.append("completed:p<alpha" if ok else "completed:p>=alpha")
            elif phase == "Phase 1":
                labels.append(1); reasons.append("completed:phase1_no_pvalue")
            elif mode == "lenient":
                labels.append(1); reasons.append("completed:no_pvalue_lenient")
            else:
                labels.append(np.nan); reasons.append("excluded:completed_no_pvalue")
        else:
            labels.append(np.nan); reasons.append(f"excluded:status_{status or 'blank'}")
    out = df[["nctid"]].copy()
    out["label"] = labels
    out["label_reason"] = reasons
    return out


def labels_from_top(paths) -> pd.DataFrame:
    """Read one or more TOP-style CSVs and return nctid,label (dedup, keep last)."""
    frames = [pd.read_csv(p, usecols=lambda c: c in {"nctid", "label", "phase"}) for p in paths]
    lab = pd.concat(frames, ignore_index=True).drop_duplicates("nctid", keep="last")
    lab["label_reason"] = "TOP"
    return lab[["nctid", "label", "label_reason"]]



# ---------------------------------------------------------------- PR 3 (not implemented yet)
def cohort(trials: pd.DataFrame) -> pd.DataFrame:
    """PR 3: Phase 2 (and Phase 1/2) oncology drug/biologic trials with a final status,
    finished 2005-2019. Uses `condition_ancestors` ("Neoplasms") from data.load_trials()."""
    raise NotImplementedError("PR 3")


def progression_labels(trials: pd.DataFrame, cohort_df: pd.DataFrame) -> pd.DataFrame:
    """PR 3: label 1 if a cohort trial's drug appears in a later Phase 3 (or 2/3) oncology trial
    for an overlapping condition. Returns nctid, label, label_source, matched_phase3_nct."""
    raise NotImplementedError("PR 3")


def attach_labels(trials: pd.DataFrame, lab: pd.DataFrame, phase: str | None = None) -> pd.DataFrame:
    """Join labels onto trials; drop unlabeled trials and trials without a start date."""
    df = trials.merge(lab, on="nctid").dropna(subset=["label", "start_date"])
    df["label"] = df["label"].astype(int)
    if phase:
        df = df[df.phase == phase]
    return df.reset_index(drop=True)
