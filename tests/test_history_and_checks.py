"""History features and label checks on hand-built trials. Run: python tests/test_history_and_checks.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from trialpos import history as H, labels as L

LUNG = (["Lung Neoplasms"], ["Neoplasms"])
BREAST = (["Breast Neoplasms"], ["Neoplasms"])
DIAB = (["Diabetes Mellitus"], ["Metabolic Diseases"])


def trial(nct, phase, start, drugs, cond=LUNG, sponsor="Other Co", status="Completed"):
    start = pd.Timestamp(start)
    return {"nctid": nct, "phase": phase, "overall_status": status, "study_type": "Interventional",
            "start_date": start, "completion_date": start + pd.DateOffset(years=2),
            "primary_completion_date": start + pd.DateOffset(years=2),
            "interventions": [{"type": "Drug", "name": d} for d in drugs], "intervention_types": ["Drug"],
            "intervention_names": list(drugs), "intervention_mesh_terms": [],
            "conditions": list(cond[0]), "conditions_mesh_terms": list(cond[0]), "condition_ancestors": list(cond[1]),
            "brief_title": nct, "lead_sponsor": sponsor}


TRIALS = pd.DataFrame([
    trial("ACME_P2_old", "Phase 2", "2008-01-01", ["Drug Q"], sponsor="Acme Inc."),
    trial("ACME_P3_old", "Phase 3", "2009-01-01", ["Drug Q"], cond=BREAST, sponsor="ACME, Inc"),
    trial("ACME_diab", "Phase 1", "2009-06-01", ["Drug D"], cond=DIAB, sponsor="Acme Inc"),
    trial("X_P1", "Phase 1", "2007-01-01", ["Drug X"]),
    trial("X_P2_other", "Phase 2", "2008-01-01", ["Drug X"], cond=BREAST),
    trial("CIS_P3", "Phase 3", "2005-01-01", ["Cisplatin"]),
    trial("CIS_P2", "Phase 2", "2006-01-01", ["Cisplatin"]),
    trial("LUNG_P3", "Phase 3", "2009-03-01", ["Drug R"]),
    # the cohort trial: Acme, new drug X + background cisplatin, lung, starts 2010
    trial("TARGET", "Phase 2", "2010-01-01", ["Drug X", "Cisplatin"], sponsor="Acme Incorporated"),
    # same-day and later trials must not be counted
    trial("SAME_DAY", "Phase 3", "2010-01-01", ["Drug X"], sponsor="Acme Inc."),
    trial("LATER", "Phase 3", "2013-01-01", ["Drug X"], sponsor="Acme Inc."),
])


def test_normalize_sponsor():
    assert H.normalize_sponsor("ACME, Inc") == H.normalize_sponsor("Acme Incorporated") == "acme"
    assert H.normalize_sponsor("Merck Sharp & Dohme LLC") == H.normalize_sponsor("Merck Sharp & Dohme Corp.")


def test_history_features():
    co = L.cohort(TRIALS)
    lab = L.progression_labels(TRIALS, cohort_df=co)
    t = lab.set_index("nctid").loc["TARGET"]
    assert t.label == 1 and t.new_drugs == "drugx" and t.background_drugs == "cisplatin"
    h = H.history_features(TRIALS, co, lab).set_index("nctid").loc["TARGET"]
    assert h.sponsor_prior_trials == 3            # Acme P2, Acme P3, Acme diabetes P1 (not same-day/later)
    assert h.sponsor_prior_phase3 == 1
    assert h.sponsor_prior_onc_phase2 == 1        # diabetes trial is not oncology
    assert h.drug_prior_trials == 2               # X_P1 and X_P2_other only; cisplatin ignored as background
    assert h.drug_prior_phase2 == 1
    assert h.drug_years_since_first == 3.0        # first seen 2007-01-01
    assert h.condition_prior_trials == 5          # lung: ACME_P2_old, X_P1, CIS_P3, CIS_P2, LUNG_P3
    assert h.condition_prior_phase3 == 2          # CIS_P3, LUNG_P3
    # without the labels, background cisplatin counts too
    h2 = H.history_features(TRIALS, co).set_index("nctid").loc["TARGET"]
    assert h2.drug_prior_trials == 2              # max(X: 2, cisplatin: 2)
    assert list(H.history_features(TRIALS, co).columns) == ["nctid"] + H.HISTORY_COLUMNS


def test_cto_and_agreement_and_handcheck():
    co = L.cohort(TRIALS)
    lab = L.progression_labels(TRIALS, cohort_df=co)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "phase2_CTO_rf.csv"
        pd.DataFrame({"nct_id": ["TARGET", "ACME_P2_old", "ZZZ", "X_P2_other"], "linkage": [0, 1, 1, -1],
                      "pred_proba": [0.9, 0.2, 0.7, 0.4]}).to_csv(p, index=False)
        cto = L.cto_labels(str(p))
    assert set(cto.columns) == {"nctid", "cto_label", "cto_score_label"}
    assert cto.set_index("nctid").cto_label.isna()["X_P2_other"]                 # -1 = unknown -> NaN
    assert L.agreement(lab, cto, "cto_score_label")["n_overlap"] == 3
    ag = L.agreement(lab, cto, "cto_label")
    assert ag["n_overlap"] == 2 and ag["agreement"] == 0.0    # TARGET (ours 1, CTO 0), ACME_P2_old (ours 0, CTO 1)
    lab2 = lab.merge(cto, on="nctid", how="left")
    sheet = L.handcheck_sample(lab2, TRIALS)
    assert {"trial_link", "correct (y/n)", "error type", "why_sampled"} <= set(sheet.columns)
    assert sheet.nctid.is_unique


if __name__ == "__main__":
    test_normalize_sponsor(); test_history_features(); test_cto_and_agreement_and_handcheck()
    print("history + label check tests passed")
