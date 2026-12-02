"""Hand-built trials covering each labeling rule. Run: python tests/test_progression_labels.py

P2_late tests the cohort window; the 7-year follow-up check uses today's date."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from trialpos import labels as L

LUNG = (["Carcinoma, Non-Small-Cell Lung", "Lung Neoplasms"], ["Neoplasms", "Lung Diseases"])
BREAST = (["Breast Neoplasms"], ["Neoplasms", "Breast Diseases"])


def trial(nct, phase, start, drugs, cond=LUNG, status="Completed", end=None, mesh_drugs=(), types=("Drug",),
          purpose="Treatment"):
    start = pd.Timestamp(start)
    return {
        "nctid": nct, "phase": phase, "overall_status": status, "study_type": "Interventional",
        "start_date": start, "completion_date": pd.Timestamp(end) if end else start + pd.DateOffset(years=2),
        "primary_completion_date": pd.Timestamp(end) if end else start + pd.DateOffset(years=2),
        "interventions": [{"type": types[0], "name": d} for d in drugs],
        "intervention_types": sorted(set(types)), "intervention_names": list(drugs),
        "intervention_mesh_terms": list(mesh_drugs), "conditions": [c for c in cond[0]],
        "conditions_mesh_terms": list(cond[0]), "condition_ancestors": list(cond[1]),
        "brief_title": nct, "lead_sponsor": "x", "primary_purpose": purpose,
    }


ROWS = [
    # 1. new drug X, later Phase 3 in lung -> 1
    trial("P2_X", "Phase 2", "2010-01-01", ["Drug X 100 mg"]),
    trial("P3_X", "Phase 3", "2013-01-01", ["drug x"]),
    # 2. new drug Y, never reaches Phase 3 -> 0
    trial("P2_Y", "Phase 2", "2010-01-01", ["Drug Y"]),
    # 3. Y2 reaches Phase 3 only in breast cancer -> 0 (no condition overlap)
    trial("P2_Y2", "Phase 2", "2010-01-01", ["Drug Y2"]),
    trial("P3_Y2_breast", "Phase 3", "2012-01-01", ["Drug Y2"], cond=BREAST),
    # 4. Z + cisplatin; cisplatin already in lung Phase 3 (2005) and again later; Z never -> 0
    trial("P3_cis_old", "Phase 3", "2005-01-01", ["Cisplatin"]),
    trial("P2_Z_cis", "Phase 2", "2010-01-01", ["Drug Z", "Cisplatin"]),
    trial("P3_cis_new", "Phase 3", "2014-01-01", ["Cisplatin"]),
    # 5. only background drug -> excluded
    trial("P2_cis_only", "Phase 2", "2011-01-01", ["Cisplatin 75 mg/m2"]),
    # 6. placebo + W, later Phase 3 of W -> 1 (placebo ignored)
    trial("P2_W", "Phase 2", "2010-01-01", ["Placebo", "Drug W"]),
    trial("P3_W", "Phase 2/Phase 3", "2012-06-01", ["Drug W"]),
    # 7. V already in a breast Phase 3 before; lung Phase 2 -> excluded under any_oncology,
    #    new drug under "condition" (and a later lung Phase 3 makes it 1)
    trial("P3_V_breast", "Phase 3", "2008-01-01", ["Drug V"], cond=BREAST),
    trial("P2_V_lung", "Phase 2", "2010-01-01", ["Drug V"]),
    trial("P3_V_lung", "Phase 3", "2013-01-01", ["Drug V"]),
    # 8-10. not in cohort: non-oncology, still recruiting, finished after 2019
    trial("P2_diabetes", "Phase 2", "2010-01-01", ["Drug D"], cond=(["Diabetes Mellitus, Type 2"], ["Metabolic Diseases"])),
    trial("P2_recruiting", "Phase 2", "2018-01-01", ["Drug R"], status="Recruiting"),
    trial("P2_late", "Phase 2", "2019-01-01", ["Drug L"], end="2021-03-01"),
    # 11. Phase 1/2 included and flagged; MeSH match despite different names (MK-3475 vs Keytruda)
    trial("P12_pembro", "Phase 1/Phase 2", "2010-01-01", ["MK-3475"], mesh_drugs=["Pembrolizumab"]),
    trial("P3_pembro", "Phase 3", "2014-01-01", ["Keytruda"], mesh_drugs=["Pembrolizumab"]),
    # 12. shared condition only via generic "Neoplasms" -> no overlap -> 0
    trial("P2_G", "Phase 2", "2010-01-01", ["Drug G"], cond=(["Neoplasms", "Lung Neoplasms"], ["Neoplasms"])),
    trial("P3_G", "Phase 3", "2013-01-01", ["Drug G"], cond=(["Neoplasms", "Breast Neoplasms"], ["Neoplasms"])),
    # 13. Phase 3 of the same drug that started BEFORE the Phase 2 is not evidence of advancing from it
    trial("P3_H_first", "Phase 3", "2009-01-01", ["Drug H"], cond=BREAST),
    trial("P2_H", "Phase 2", "2010-01-01", ["Drug H"], cond=BREAST),
    # 14. 7-year window: Phase 3 9 years later -> 0 (advanced_after_horizon)
    trial("P2_slow", "Phase 2", "2008-01-01", ["Drug S"]),
    trial("P3_slow", "Phase 3", "2017-01-01", ["Drug S"]),
    # 15. alias learned from single-drug trials: "LBH589" named alone with MeSH Panobinostat (twice)
    trial("ALIAS_1", "Phase 1", "2006-01-01", ["LBH589"], mesh_drugs=["Panobinostat"]),
    trial("ALIAS_2", "Phase 1", "2006-06-01", ["LBH589"], mesh_drugs=["Panobinostat"]),
    trial("P2_lbh", "Phase 2", "2010-01-01", ["LBH589"]),                       # no MeSH, code name only
    trial("P3_pano", "Phase 3", "2013-01-01", ["Panobinostat"], mesh_drugs=["Panobinostat"]),
    # 16. vaccine trials sharing only the adjuvant must not match each other
    trial("P2_vacc", "Phase 2", "2010-01-01", ["Peptide Vaccine A", "Incomplete Freund's Adjuvant"]),
    trial("P3_vacc", "Phase 3", "2013-01-01", ["Peptide Vaccine B", "Incomplete Freund s Adjuvant"]),
    # 17. salt name of an established drug is background, not new
    trial("P3_soraf", "Phase 3", "2006-01-01", ["Sorafenib"]),
    trial("P2_soraf", "Phase 2", "2010-01-01", ["Sorafenib Tosylate"]),
    # ---- v2 rules (from the hand-check)
    # 18. route prefix on a background drug: "Intraperitoneal Gemcitabine" == gemcitabine -> excluded
    trial("P3_gem_old", "Phase 3", "2004-01-01", ["Gemcitabine"]),
    trial("P2_ip_gem", "Phase 2", "2010-01-01", ["Intraperitoneal Gemcitabine"]),
    # 19. cell procedures filed as Biological are not drugs -> no drug names
    trial("P2_bmt", "Phase 2", "2010-01-01", ["Donor Lymphocyte Infusion (DLI)", "Hematopoietic Stem Cell Transplant (HSCT)"],
          types=("Biological",)),
    # 20. polycystic ovary syndrome reaches Neoplasms only through Cysts: not oncology, not in cohort or evidence
    trial("P2_pcos", "Phase 2", "2010-01-01", ["Drug P"], cond=(["Polycystic Ovary Syndrome"],
          ["Ovarian Cysts", "Cysts", "Neoplasms", "Ovarian Diseases", "Gonadal Disorders"])),
    trial("P2_onc_anchor", "Phase 2", "2010-01-01", ["Drug Q"], cond=(["Thymoma"],
          ["Neoplasms by Histologic Type", "Neoplasms"])),
    # 21. GIST vs gastric adenocarcinoma share only "Gastrointestinal Neoplasms" -> no overlap -> 0
    trial("P2_gist", "Phase 2", "2010-01-01", ["Drug E"], cond=(["Gastrointestinal Stromal Tumors", "Gastrointestinal Neoplasms"],
          ["Neoplasms by Site", "Neoplasms"])),
    trial("P3_gastric", "Phase 3", "2013-01-01", ["Drug E"], cond=(["Stomach Neoplasms", "Gastrointestinal Neoplasms"],
          ["Neoplasms by Site", "Neoplasms"])),
    # 22. supportive care: the Phase 2 is left out; a supportive-care Phase 3 isn't evidence
    trial("P2_support", "Phase 2", "2010-01-01", ["Minocycline"], purpose="Supportive Care"),
    trial("P2_K", "Phase 2", "2010-01-01", ["Drug K"]),
    trial("P3_K_support", "Phase 3", "2012-01-01", ["Drug K"], purpose="Supportive Care"),
    # 23. started before 2000 (drug histories incomplete) -> not in cohort
    trial("P2_1998", "Phase 2", "1998-03-01", ["Drug O"], end="2006-01-01"),
]
TRIALS = pd.DataFrame(ROWS)


def get(lab, nct):
    return lab.set_index("nctid").loc[nct]


def test_cohort():
    co, funnel = L.cohort(TRIALS, return_funnel=True)
    ids = set(co.nctid)
    assert {"P2_X", "P2_Y", "P2_Z_cis", "P2_W", "P12_pembro", "P2_V_lung"} <= ids
    assert not ids & {"P2_diabetes", "P2_recruiting", "P2_late", "P3_X", "P3_W"}
    assert bool(co.set_index("nctid").loc["P12_pembro", "is_phase12"])
    assert funnel.n_trials.is_monotonic_decreasing


def test_labels_default():
    lab = L.progression_labels(TRIALS)
    assert get(lab, "P2_X").label == 1 and get(lab, "P2_X").matched_phase3_nct == "P3_X"
    assert get(lab, "P2_X").years_to_phase3 == 3.0
    assert get(lab, "P2_Y").label == 0
    assert get(lab, "P2_Y2").label == 0                                   # Phase 3 only in breast
    z = get(lab, "P2_Z_cis")
    assert z.label == 0 and z.new_drugs == "drugz" and z.background_drugs == "cisplatin"
    assert np.isnan(get(lab, "P2_cis_only").label) and get(lab, "P2_cis_only").label_reason == "excluded:no_new_drug"
    assert get(lab, "P2_W").label == 1 and "placebo" not in get(lab, "P2_W").new_drugs
    assert np.isnan(get(lab, "P2_V_lung").label)                         # V was in an earlier breast Phase 3
    assert get(lab, "P12_pembro").label == 1 and get(lab, "P12_pembro").matched_phase3_nct == "P3_pembro"
    assert get(lab, "P2_G").label == 0                                    # only "Neoplasms" in common
    assert np.isnan(get(lab, "P2_H").label)                               # H already in Phase 3 before
    slow = get(lab, "P2_slow")
    assert slow.label == 0 and slow.label_reason == "advanced_after_horizon" and slow.years_to_phase3 == 9.0
    assert get(lab, "P2_lbh").label == 1 and get(lab, "P2_lbh").matched_phase3_nct == "P3_pano"   # via alias
    v = get(lab, "P2_vacc")
    assert v.label == 0 and "freund" not in v.new_drugs                   # adjuvant ignored, vaccines differ
    assert np.isnan(get(lab, "P2_soraf").label)                           # sorafenib tosylate == sorafenib


def test_no_horizon():
    lab = L.progression_labels(TRIALS, horizon_years=None)
    assert get(lab, "P2_slow").label == 1


def test_alias_map():
    alias = L.build_alias_map(TRIALS)
    assert alias.get("lbh589") == "panobinostat"
    assert L.clean_drug_name("Sorafenib Tosylate 400 mg") == {"sorafenib"}
    assert L.clean_drug_name("Incomplete Freund's Adjuvant") == set()
    assert L.clean_drug_name("Therapeutic Allogeneic Lymphocytes") == set()
    assert L._mesh_drug_keys({"intervention_mesh_terms": ["Immunoenzyme Techniques", "Panobinostat"]}) == {"panobinostat"}
    # regimen names and supportive items are not drugs under test
    assert L.clean_drug_name("mFOLFOX6") == set() and L.clean_drug_name("R-CHOP") == set()
    assert L.clean_drug_name("FOLFIRINOX") == set() and L.clean_drug_name("Plerixafor") == set()
    assert L.clean_drug_name("Donor Lymphocyte Infusion") == set()
    assert L.clean_drug_name("Xeloda") == {"xeloda"}                     # capecitabine brand is a drug, not XELOX
    # manual aliases apply to MeSH keys too
    row = {"intervention_mesh_terms": ["AZD 6244"], "interventions": [{"type": "Drug", "name": "130-nm Albumin-bound Paclitaxel"}]}
    assert L.drug_keys(row, alias) == {"selumetinib", "albuminboundpaclitaxel"}


def test_v2_rules():
    co = L.cohort(TRIALS)
    ids = set(co.nctid)
    assert "P2_onc_anchor" in ids and not ids & {"P2_pcos", "P2_support", "P2_1998"}
    assert not L.is_oncology(TRIALS.set_index("nctid").loc["P2_pcos"]) and L._is_oncology_v1(TRIALS.set_index("nctid").loc["P2_pcos"])
    lab = L.progression_labels(TRIALS)
    ip = get(lab, "P2_ip_gem")
    assert np.isnan(ip.label) and ip.label_reason == "excluded:no_new_drug" and ip.background_drugs == "gemcitabine"
    assert get(lab, "P2_bmt").label_reason == "excluded:no_drug_names"
    assert get(lab, "P2_gist").label == 0                                 # only "Gastrointestinal Neoplasms" shared
    assert get(lab, "P2_K").label == 0                                    # supportive-care Phase 3 isn't evidence
    assert get(lab, "P2_X").matched_condition == "carcinoma, non-small-cell lung; lung neoplasms"
    # benign / precancerous under Neoplasms; MDS named only in the condition text
    ak = {"conditions": ["Actinic Keratosis"], "conditions_mesh_terms": ["Keratosis, Actinic"],
          "condition_ancestors": ["Precancerous Conditions", "Neoplasms", "Skin Diseases"]}
    fib = {"conditions": ["Uterine Fibroids"], "conditions_mesh_terms": ["Leiomyoma"],
           "condition_ancestors": ["Neoplasms, Muscle Tissue", "Neoplasms by Histologic Type", "Neoplasms"]}
    lms = {"conditions": ["Leiomyosarcoma"], "conditions_mesh_terms": ["Leiomyosarcoma", "Leiomyoma"],
           "condition_ancestors": ["Neoplasms by Histologic Type", "Neoplasms"]}
    mds = {"conditions": ["Myelodysplastic Syndromes"], "conditions_mesh_terms": ["Myelodysplastic Syndromes"],
           "condition_ancestors": ["Bone Marrow Diseases", "Hematologic Diseases"]}
    assert not L.is_oncology(ak) and not L.is_oncology(fib) and L.is_oncology(lms) and L.is_oncology(mds)
    assert L.clean_drug_name("Autologous dendritic cell vaccine") == set() and L.clean_drug_name("FUFA") == set()
    assert L.clean_drug_name("Systemic chemotherapy") == set()
    # name cleaning cases found in the hand-check
    assert L.clean_drug_name("Prolonged 6-hr infusion of gemcitabine") == {"gemcitabine"}
    assert L.clean_drug_name("neoadjuvant docetaxel/cisplatin/fluorouracil") == {"docetaxel", "cisplatin", "fluorouracil"}
    assert L.clean_drug_name("No neoadjuvant chemotherapy before definitive CCRT") == set()
    assert L.clean_drug_name("Glevec is the brand name for imatinib") == {"glevec", "imatinib"}
    assert L.clean_drug_name("Targeted Molecular Therapy") == set() and L.clean_drug_name("Tyrosine Kinase Inhibitor") == set()
    assert L.clean_drug_name("Bevacizumab 15 mg/kg day 1") == {"bevacizumab"}
    assert L.clean_drug_name("Nivolumab 3 mg/kg every 2 weeks") == {"nivolumab"}
    assert L.clean_drug_name("Pembrolizumab combination") == {"pembrolizumab"}
    assert L.clean_drug_name("CTL019 T cells") == {"ctl019"} and L.clean_drug_name("T-DM1") == {"tdm1"}
    assert L.clean_drug_name("Vitamin D3") == {"vitamind3"} and L.clean_drug_name("CAR T cells") == set()
    assert L.clean_drug_name("Transarterial chemoembolization") == set() and L.clean_drug_name("Cystectomy") == set()
    assert L._mesh_drug_keys({"intervention_mesh_terms": ["Adjuvants, Immunologic", "Molecular Targeted Therapy",
                                                          "Betibeglogene autotemcel", "Sugars", "Panobinostat"]}) == {"panobinostat"}


def test_compare_versions():
    new = L.progression_labels(TRIALS)
    old = pd.concat([new[new.nctid != "P2_ip_gem"],
                     pd.DataFrame([{"nctid": "P2_pcos", "label": 1.0, "label_reason": "advanced_to_phase3"},
                                   {"nctid": "P2_support", "label": 0.0, "label_reason": "no_later_phase3"},
                                   {"nctid": "P2_ip_gem", "label": 1.0, "label_reason": "advanced_to_phase3"}])],
                    ignore_index=True)
    cmp = L.compare_versions(TRIALS, old, new)
    ch = cmp["changed"].set_index("nctid")
    assert ch.loc["P2_pcos", "why_left_cohort"] == "not cancer (v2 oncology rule)"
    assert ch.loc["P2_support", "why_left_cohort"] == "supportive care"
    assert ch.loc["P2_ip_gem", "old"] == "advanced" and ch.loc["P2_ip_gem", "new"] == "excluded"
    now = cmp["summary"]["old_positives_now"]
    assert now["not in cohort"] == 1 and now["excluded"] == 1 and now["advanced"] == int((new.label == 1).sum())


def test_labels_condition_background():
    lab = L.progression_labels(TRIALS, background="condition")
    v = get(lab, "P2_V_lung")
    assert v.label == 1 and v.matched_phase3_nct == "P3_V_lung"          # breast Phase 3 no longer background
    assert get(lab, "P2_Z_cis").background_drugs == "cisplatin"          # earlier LUNG Phase 3 still is


def test_report():
    lab = L.progression_labels(TRIALS)
    rep = L.label_report(TRIALS, lab)
    assert rep["n_labeled"] == int(lab.label.notna().sum())
    assert 0 < rep["base_rate"] < 1 and len(rep["spot_check"]) > 0


if __name__ == "__main__":
    test_cohort(); test_labels_default(); test_no_horizon(); test_alias_map(); test_v2_rules(); test_compare_versions()
    test_labels_condition_background(); test_report()
    print("progression label tests passed")
