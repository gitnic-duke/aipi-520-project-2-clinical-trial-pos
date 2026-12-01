"""
History features (PR 5): how much track record a trial's sponsor, drug and cancer type had BEFORE it started.

Every count uses only trials whose start_date is strictly earlier than the trial being described, so nothing
from the future leaks in. We use counts only, never earlier success rates: an earlier trial's outcome may not
have been known yet when this one started.

  history_features(trials, cohort_df, lab=None) -> DataFrame: nctid + HISTORY_COLUMNS

Columns
  sponsor_prior_trials         earlier interventional Phase 1-3 trials by the same lead sponsor
  sponsor_prior_phase3         ... of which Phase 3 or Phase 2/3
  sponsor_prior_onc_phase2     earlier Phase 2 or 1/2 oncology trials by the same sponsor
  drug_prior_trials            earlier trials of the trial's new drug(s) (max over its new drugs)
  drug_prior_phase2            ... of which Phase 2 or 1/2
  drug_years_since_first       years since the new drug first appeared in the registry (0 if this is its first trial)
  condition_prior_trials       earlier oncology trials sharing a specific condition (max over its conditions)
  condition_prior_phase3       ... of which Phase 3 or Phase 2/3
"""
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .labels import COHORT_PHASES, EVIDENCE_PHASES, build_alias_map, condition_keys, drug_keys, is_oncology

HISTORY_COLUMNS = ["sponsor_prior_trials", "sponsor_prior_phase3", "sponsor_prior_onc_phase2",
                   "drug_prior_trials", "drug_prior_phase2", "drug_years_since_first",
                   "condition_prior_trials", "condition_prior_phase3"]

_SUFFIX_RE = re.compile(r"\b(inc|incorporated|ltd|limited|llc|corp|corporation|co|company|gmbh|ag|sa|plc|"
                        r"bv|nv|kk|srl|spa|holdings?|group)\b\.?")


def normalize_sponsor(name) -> str:
    """'Merck Sharp & Dohme LLC' and 'Merck Sharp & Dohme Corp.' -> 'merck sharp dohme'."""
    t = re.sub(r"[^a-z0-9 ]", " ", str(name or "").lower())
    t = _SUFFIX_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


class _Timeline:
    """For each key, sorted start dates of the trials that carry it; counts trials before a date."""

    def __init__(self):
        self._raw = defaultdict(list)
        self._sorted = {}

    def add(self, key, date):
        if key and pd.notna(date):
            self._raw[key].append(date.value)          # int64 ns, fast to search

    def freeze(self):
        self._sorted = {k: np.sort(np.asarray(v, dtype="int64")) for k, v in self._raw.items()}
        self._raw = None
        return self

    def count_before(self, key, date):
        arr = self._sorted.get(key)
        return 0 if arr is None else int(np.searchsorted(arr, date.value, side="left"))

    def first(self, key):
        arr = self._sorted.get(key)
        return None if arr is None or len(arr) == 0 else pd.Timestamp(arr[0])


def history_features(trials: pd.DataFrame, cohort_df: pd.DataFrame, lab: pd.DataFrame | None = None,
                     alias: dict | None = None) -> pd.DataFrame:
    """Compute HISTORY_COLUMNS for each cohort trial from the whole registry table `trials`.

    lab: progression_labels() output; its `new_drugs` decide which drugs count (background drugs like
    cisplatin would otherwise dominate the drug counts). Without it, all of the trial's drugs are used.
    alias: name -> MeSH aliases (default: learned from `trials`, same as progression_labels()).
    """
    alias = build_alias_map(trials) if alias is None else alias
    t = trials[trials["start_date"].notna()]
    is_p3 = t["phase"].isin(EVIDENCE_PHASES).values
    is_p2 = t["phase"].isin(COHORT_PHASES).values
    onc = t.apply(is_oncology, axis=1).values

    sp_all, sp_p3, sp_onc2 = _Timeline(), _Timeline(), _Timeline()
    dr_all, dr_p2 = _Timeline(), _Timeline()
    cd_all, cd_p3 = _Timeline(), _Timeline()
    for i, (_, r) in enumerate(t.iterrows()):
        d, sp = r["start_date"], normalize_sponsor(r.get("lead_sponsor"))
        sp_all.add(sp, d)
        if is_p3[i]:
            sp_p3.add(sp, d)
        if is_p2[i] and onc[i]:
            sp_onc2.add(sp, d)
        for k in drug_keys(r, alias):
            dr_all.add(k, d)
            if is_p2[i]:
                dr_p2.add(k, d)
        if onc[i]:
            for c in condition_keys(r):
                cd_all.add(c, d)
                if is_p3[i]:
                    cd_p3.add(c, d)
    for tl in (sp_all, sp_p3, sp_onc2, dr_all, dr_p2, cd_all, cd_p3):
        tl.freeze()

    new_drugs = {}
    if lab is not None and "new_drugs" in lab:
        new_drugs = {n: [k for k in str(s).split("; ") if k] for n, s in zip(lab["nctid"], lab["new_drugs"].fillna(""))}

    rows = []
    for _, r in cohort_df.iterrows():
        d, sp = r["start_date"], normalize_sponsor(r.get("lead_sponsor"))
        drugs = new_drugs.get(r["nctid"]) or sorted(drug_keys(r, alias))
        conds = condition_keys(r)
        firsts = [f for f in (dr_all.first(k) for k in drugs) if f is not None and f < d]
        rows.append({
            "nctid": r["nctid"],
            "sponsor_prior_trials": sp_all.count_before(sp, d),
            "sponsor_prior_phase3": sp_p3.count_before(sp, d),
            "sponsor_prior_onc_phase2": sp_onc2.count_before(sp, d),
            "drug_prior_trials": max((dr_all.count_before(k, d) for k in drugs), default=0),
            "drug_prior_phase2": max((dr_p2.count_before(k, d) for k in drugs), default=0),
            "drug_years_since_first": round((d - min(firsts)).days / 365.25, 1) if firsts else 0.0,
            "condition_prior_trials": max((cd_all.count_before(c, d) for c in conds), default=0),
            "condition_prior_phase3": max((cd_p3.count_before(c, d) for c in conds), default=0),
        })
    return pd.DataFrame(rows, columns=["nctid"] + HISTORY_COLUMNS)
