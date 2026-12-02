"""
Labels.

Main label (used for every final result): `progression_labels` - does a new drug in a Phase 2 (or Phase 1/2)
oncology trial reach a Phase 3 or Phase 2/3 trial for an overlapping cancer within 7 years? `cohort` picks the
trials; `label_report`, `cto_labels`, `agreement` and `handcheck_sample` check the labels.

Earlier options from Daniel's notebook (section 2, unchanged), kept to reproduce the first all-phase run:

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



# ---------------------------------------------------------------- Phase 2 -> 3 progression labels (main label)
"""
Progression labels (the project's main label).

A Phase 2 oncology drug trial counts as a success (1) when one of its NEW drugs later shows up in a
Phase 3 (or Phase 2/3) oncology trial for an overlapping condition; otherwise 0.

Decisions (see project_notes.md for the reasoning):
  * Background drugs: a drug that already appeared in an oncology Phase 3 trial BEFORE this trial
    started is treated as background (chemo backbone, supportive care) and ignored. Trials with no
    new drug are excluded. background="condition" only treats a drug as background if that earlier
    Phase 3 was for an overlapping condition (keeps repurposing trials).
  * Overlap: the two trials share a condition MeSH term, ignoring generic terms like "Neoplasms".
  * Evidence: Phase 3 and Phase 2/3 trials both count, any status, starting after this trial starts.
  * Cohort: Phase 2 plus Phase 1/2 (flagged in `is_phase12`), drug or biologic, oncology, final status
    (Completed / Terminated / Withdrawn), primary completion 2005-2019.
  * Placebo, standard-of-care and similar non-drug names are dropped before matching.
"""
from collections import defaultdict

COHORT_PHASES = ("Phase 2", "Phase 1/Phase 2")
EVIDENCE_PHASES = ("Phase 3", "Phase 2/Phase 3")
FINAL_STATUSES = ("Completed", "Terminated", "Withdrawn")
DRUG_TYPES = ("Drug", "Biological")

# condition terms too broad to show two trials target the same cancer
GENERIC_CONDITION_TERMS = {
    "neoplasms", "neoplasm metastasis", "neoplasms, second primary", "neoplastic processes",
    "carcinoma", "adenocarcinoma", "recurrence", "disease", "syndrome", "neoplasm, residual",
    "neoplasms, multiple primary", "tumors", "cancer", "solid tumor", "solid tumors",
}
# intervention names / MeSH terms that are not a drug being tested (compared after norm_key())
NON_DRUG_TERMS = {
    "placebo", "placebos", "saline", "normal saline", "sodium chloride", "vehicle", "sham",
    "standard of care", "standard-of-care", "soc", "usual care", "best supportive care", "supportive care",
    "observation", "watchful waiting", "no intervention", "no treatment", "control",
    "chemotherapy", "standard chemotherapy", "combination chemotherapy", "radiotherapy", "radiation",
    "radiation therapy", "surgery", "investigator's choice", "physician's choice", "treatment of physician's choice",
    "laboratory biomarker analysis", "pharmacological study", "pharmacokinetic study",
    "quality-of-life assessment", "questionnaire administration", "biospecimen collection",
    # added after the first real-data run: shared vaccine adjuvants, donor cell infusions,
    # and transplant / supportive-care drugs that are not the cancer drug under test
    "incomplete freund's adjuvant", "freund's adjuvant", "montanide isa 51", "montanide isa-51", "montanide",
    "therapeutic allogeneic lymphocytes", "allogeneic lymphocytes", "donor lymphocyte infusion",
    "mycophenolate mofetil", "mycophenolic acid", "tacrolimus", "cyclosporine", "cyclosporin", "ciclosporin",
    "filgrastim", "pegfilgrastim", "ondansetron", "granisetron", "aprepitant", "allopurinol", "mesna",
    "thymoglobulin", "antithymocyte globulin", "anti-thymocyte globulin", "antilymphocyte serum",
    "diphenhydramine", "acetaminophen", "famotidine", "ranitidine", "cimetidine", "hydrocortisone",
    "dexamethasone", "methylprednisolone",
    # added after the second run
    "plerixafor", "donor lymphocyte", "donor lymphocytes", "donor lymphocyte infusions",
}
# chemotherapy regimen names (built from established drugs; matching on them links unrelated trials)
_REGIMEN_RE = re.compile(r"^(m)?folf|^xel(ox|iri)$|^cape?ox$|chop\d*$|^r?cvp$|^abvd|beacopp|^r?ice$|^r?dhap|"
                         r"^r?gemox|^flot\d*$|^hypercvad|^(dd)?mvac$|^codoxm|^bep$|^vip$|^tpf$|^ec[fx]$|^eo[fx]$|"
                         r"^fec\d*$|^tac$|^cmf$|^vac$|^vdc$|^ivac$")
# hand-written aliases for names whose own MeSH term is the alias (so they can't be learned)
MANUAL_ALIASES = {
    "130nmalbuminboundpaclitaxel": "albuminboundpaclitaxel", "nabpaclitaxel": "albuminboundpaclitaxel",
    "abi007": "albuminboundpaclitaxel", "paclitaxelalbuminstabilizednanoparticleformulation": "albuminboundpaclitaxel",
    "azd6244": "selumetinib", "arry142886": "selumetinib",
}
# MeSH terms for procedures and lab methods (they show up in the intervention MeSH list)
_NON_DRUG_RE = re.compile(r"technique|chain reaction|analysis|assay|imaging|tomography|cytometry|biopsy|"
                          r"questionnaire|microscopy|profiling|sequencing|staining|immunohistochem|chromatograph|"
                          r"spectrometr|transplantation|radiotherap|surgical|diagnostic", re.I)
_ONCOLOGY_RE = re.compile(r"cancer|carcinom|neoplas|tumou?r|lymphom|leukemi|leukaemi|melanom|myelom|sarcom|"
                          r"gliom|glioblastom|blastoma|mesotheliom|malignan|metasta", re.I)
_DOSE_RE = re.compile(r"\b\d+(\.\d+)?\s*(mg|mcg|ug|µg|g|ml|mg/kg|mg/m2|mg/m²|iu|units?|%)\b", re.I)
_FORM_WORDS = re.compile(r"\b(tablets?|capsules?|injections?|infusions?|oral|intravenous|iv|subcutaneous|sc|po|"
                         r"dose|doses|dosing|high|low|arm|cohort|regimen|therapy|treatment|hydrochloride|hcl|"
                         r"dihydrochloride|hydrobromide|sodium|disodium|potassium|calcium|mesylate|mesilate|"
                         r"dimesylate|sulfate|acetate|citrate|maleate|tartrate|phosphate|tosylate|ditosylate|"
                         r"malate|besylate|succinate|fumarate|bromide|chloride|lactate|gluconate|"
                         r"monohydrate|trihydrate)\b", re.I)


def norm_key(s) -> str:
    """One spelling per drug name: lowercase, letters and digits only.
    "Incomplete Freund's Adjuvant" == "incomplete freund s adjuvant"; "AZD-6244" == "azd 6244" == "azd6244"."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_NON_DRUG_KEYS = {norm_key(t) for t in NON_DRUG_TERMS}


def _is_drug_key(k: str, original: str = "") -> bool:
    return (len(k) >= 3 and not k.isdigit() and k not in _NON_DRUG_KEYS
            and not _NON_DRUG_RE.search(original or k) and not _REGIMEN_RE.search(k))


def _lower_set(items):
    return {str(x).strip().lower() for x in (items if isinstance(items, (list, tuple, set, np.ndarray)) else []) if str(x).strip()}


def clean_drug_name(name: str) -> set:
    """'Pembrolizumab (MK-3475) 200 mg IV' -> {'pembrolizumab', 'mk3475'}; combos split on + / and / with.
    Returns normalized keys (see norm_key)."""
    if not name:
        return set()
    t = name.lower()
    pieces = re.split(r"[()\[\]+/;,]|\band\b|\bwith\b|\bplus\b|\bvs\.?\b|\bversus\b", t)
    out = set()
    for p in pieces:
        p = _FORM_WORDS.sub(" ", _DOSE_RE.sub(" ", p))
        p = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\-' ]", " ", p)).strip(" -")
        k = norm_key(p)
        if _is_drug_key(k, p):
            out.add(k)
    return out


def _mesh_drug_keys(row) -> set:
    return {norm_key(m) for m in _lower_set(row.get("intervention_mesh_terms"))
            if _is_drug_key(norm_key(m), m)}


def _name_drug_keys(row) -> set:
    keys = set()
    for iv in row.get("interventions") if isinstance(row.get("interventions"), (list, np.ndarray)) else []:
        if isinstance(iv, dict) and iv.get("type") in DRUG_TYPES:
            keys |= clean_drug_name(iv.get("name", ""))
    return keys


def build_alias_map(trials: pd.DataFrame, min_count: int = 2, min_share: float = 0.6) -> dict:
    """Learn name -> MeSH aliases from single-drug trials, e.g. 'lbh589' -> 'panobinostat',
    'abraxane' -> 'albuminboundpaclitaxel'. A name is mapped only when its trials name exactly one drug,
    carry exactly one intervention MeSH term, and at least min_share of them agree on that term.
    MANUAL_ALIASES are always included and win over learned ones."""
    votes = defaultdict(lambda: defaultdict(int))
    for _, r in trials.iterrows():
        mesh = _mesh_drug_keys(r)
        if len(mesh) != 1:
            continue
        ivs = [iv for iv in (r.get("interventions") if isinstance(r.get("interventions"), (list, np.ndarray)) else [])
               if isinstance(iv, dict) and iv.get("type") in DRUG_TYPES]
        if len(ivs) != 1:
            continue
        names = clean_drug_name(ivs[0].get("name", ""))
        if len(names) != 1:
            continue
        (n,), (m,) = names, mesh
        if n != m:
            votes[n][m] += 1
    alias = dict(MANUAL_ALIASES)
    for n, cnt in votes.items():
        if n in MANUAL_ALIASES:
            continue
        m, c = max(cnt.items(), key=lambda kv: kv[1])
        if c >= min_count and c / sum(cnt.values()) >= min_share:
            alias[n] = m
    return alias


def drug_keys(row, alias: dict | None = None) -> set:
    """Identity keys for a trial's drugs: intervention MeSH terms plus cleaned Drug/Biological names,
    mapped through the alias map when an alias is known."""
    keys = _mesh_drug_keys(row) | _name_drug_keys(row)
    return {alias.get(k, k) for k in keys} if alias else keys


def condition_keys(row) -> set:
    """Specific condition terms (MeSH, else raw condition text), without generic terms like 'Neoplasms'."""
    terms = _lower_set(row.get("conditions_mesh_terms")) or _lower_set(row.get("conditions"))
    return {t for t in terms if t not in GENERIC_CONDITION_TERMS}


def is_oncology(row) -> bool:
    anc = _lower_set(row.get("condition_ancestors")) | _lower_set(row.get("conditions_mesh_terms"))
    if anc:
        return "neoplasms" in anc or any("neoplasm" in a for a in anc)
    return any(_ONCOLOGY_RE.search(str(c)) for c in (row.get("conditions") or []))   # no MeSH: keyword fallback


def _has_drug(types) -> bool:
    return any(t in DRUG_TYPES for t in (types if isinstance(types, (list, tuple, set, np.ndarray)) else []))


def _end_date(df):
    col = df["primary_completion_date"] if "primary_completion_date" in df else df["completion_date"]
    return col.fillna(df["completion_date"])


def cohort(trials: pd.DataFrame, start_year=2005, end_year=2019, include_phase12=True,
           horizon_years=7, as_of=None, return_funnel=False):
    """Phase 2 (+ Phase 1/2) oncology drug/biologic trials with a final status that finished in the window,
    and that started at least `horizon_years` before `as_of` (default: today), so every trial has had the
    full window to reach Phase 3."""
    phases = COHORT_PHASES if include_phase12 else ("Phase 2",)
    as_of = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    end = _end_date(trials)
    steps = [
        ("all interventional Phase 1-3 trials", np.ones(len(trials), dtype=bool)),
        ("Phase 2" + (" or Phase 1/2" if include_phase12 else ""), trials["phase"].isin(phases).to_numpy()),
        ("drug or biologic intervention", trials["intervention_types"].map(_has_drug).to_numpy(dtype=bool)),
        ("oncology condition", None),          # computed only on rows still in the cohort (speed)
        ("final status (completed, terminated, withdrawn)", trials["overall_status"].isin(FINAL_STATUSES).to_numpy()),
        (f"finished {start_year}-{end_year}",
         (end.dt.year.between(start_year, end_year) & trials["start_date"].notna()).to_numpy(dtype=bool)),
    ]
    if horizon_years:
        cutoff = as_of - pd.DateOffset(years=horizon_years)
        steps.append((f"started at least {horizon_years} years before {as_of.date()}",
                      (trials["start_date"] <= cutoff).fillna(False).to_numpy(dtype=bool)))
    mask, funnel = np.ones(len(trials), dtype=bool), []
    for name, m in steps:
        if m is None:
            m = np.zeros(len(trials), dtype=bool)
            if mask.any():
                m[mask] = trials[mask].apply(is_oncology, axis=1).to_numpy(dtype=bool)
        mask &= m
        funnel.append({"step": name, "n_trials": int(mask.sum())})
    out = trials[mask].copy()
    out["is_phase12"] = out["phase"].eq("Phase 1/Phase 2")
    return (out, pd.DataFrame(funnel)) if return_funnel else out


def evidence_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Phase 3 and Phase 2/3 oncology drug trials (any status) used as evidence of advancing."""
    m = (trials["phase"].isin(EVIDENCE_PHASES) & trials["intervention_types"].map(_has_drug)
         & trials["start_date"].notna())
    ev = trials[m]
    return ev[ev.apply(is_oncology, axis=1)].copy()


def progression_labels(trials: pd.DataFrame, cohort_df: pd.DataFrame | None = None,
                       background: str = "any_oncology", horizon_years: float | None = 7,
                       alias: dict | None = None, **cohort_kwargs) -> pd.DataFrame:
    """Label each cohort trial by whether one of its new drugs reached Phase 3 for an overlapping condition
    within `horizon_years` of the trial's start (None = no limit).

    background: "any_oncology" (default) treats a drug as background if it appeared in ANY earlier
                oncology Phase 3; "condition" only if that earlier Phase 3 shared a condition.
    alias:      name -> MeSH aliases (default: learned from `trials` with build_alias_map()).
    Returns nctid, label (1/0/NaN), label_source, label_reason, matched_phase3_nct, years_to_phase3,
    new_drugs, background_drugs, is_phase12. years_to_phase3 is also filled for drugs that advanced
    only after the horizon (label 0, reason advanced_after_horizon).
    """
    if background not in ("any_oncology", "condition"):
        raise ValueError("background must be 'any_oncology' or 'condition'")
    co = cohort(trials, horizon_years=horizon_years, **cohort_kwargs) if cohort_df is None else cohort_df
    alias = build_alias_map(trials) if alias is None else alias
    ev = evidence_trials(trials)
    horizon = pd.DateOffset(years=horizon_years) if horizon_years else None

    # index evidence trials by drug key: key -> [(start, condition set, nctid)]
    index = defaultdict(list)
    for _, r in ev.iterrows():
        conds = condition_keys(r)
        for k in drug_keys(r, alias):
            index[k].append((r["start_date"], conds, r["nctid"]))
    for k in index:
        index[k].sort(key=lambda x: x[0])

    rows = []
    for _, r in co.iterrows():
        start, conds, keys = r["start_date"], condition_keys(r), drug_keys(r, alias)
        if not keys:
            rows.append(dict(nctid=r["nctid"], label=np.nan, label_reason="excluded:no_drug_names",
                             new_drugs="", background_drugs=""))
            continue
        new, bg = set(), set()
        for k in keys:
            earlier = [e for e in index.get(k, []) if e[0] < start and e[2] != r["nctid"]]
            if background == "condition":
                earlier = [e for e in earlier if e[1] & conds]
            (bg if earlier else new).add(k)
        if not new:
            rows.append(dict(nctid=r["nctid"], label=np.nan, label_reason="excluded:no_new_drug",
                             new_drugs="", background_drugs="; ".join(sorted(bg))))
            continue
        hits = [e for k in new for e in index.get(k, []) if e[0] > start and e[2] != r["nctid"] and (e[1] & conds)]
        first = min(hits, key=lambda e: e[0]) if hits else None
        in_time = first is not None and (horizon is None or first[0] <= start + horizon)
        reason = "advanced_to_phase3" if in_time else ("advanced_after_horizon" if first else "no_later_phase3")
        rows.append(dict(
            nctid=r["nctid"], label=1 if in_time else 0, label_reason=reason,
            matched_phase3_nct=first[2] if first else None,
            years_to_phase3=round((first[0] - start).days / 365.25, 1) if first else np.nan,
            new_drugs="; ".join(sorted(new)), background_drugs="; ".join(sorted(bg))))

    out = pd.DataFrame(rows)
    out["label_source"] = "progression"
    out = out.merge(co[["nctid", "is_phase12"]], on="nctid", how="left")
    cols = ["nctid", "label", "label_source", "label_reason", "matched_phase3_nct", "years_to_phase3",
            "new_drugs", "background_drugs", "is_phase12"]
    return out.reindex(columns=cols)


def label_report(trials: pd.DataFrame, lab: pd.DataFrame, heuristic: pd.DataFrame | None = None, seed: int = 0):
    """Summary tables for the PR / notes: reasons, base rate by start year, agreement with heuristic labels,
    and a 10 + 10 spot-check sample."""
    d = lab.merge(trials[["nctid", "start_date", "brief_title", "lead_sponsor", "overall_status"]], on="nctid", how="left")
    labeled = d.dropna(subset=["label"])
    rep = {
        "reasons": lab["label_reason"].value_counts().to_frame("n_trials"),
        "base_rate": round(float(labeled["label"].mean()), 3) if len(labeled) else float("nan"),
        "n_labeled": int(len(labeled)),
        "by_start_year": labeled.groupby(labeled["start_date"].dt.year)["label"].agg(n="count", success_rate="mean").round(3),
        "by_phase12": labeled.groupby("is_phase12")["label"].agg(n="count", success_rate="mean").round(3),
        "by_status": labeled.groupby("overall_status")["label"].agg(n="count", success_rate="mean").round(3),
        # how long advancing drugs took to reach Phase 3: checks whether the 2019 cutoff leaves enough time
        "years_to_phase3": labeled.loc[labeled.label == 1, "years_to_phase3"].describe(
            percentiles=[.25, .5, .75, .9]).round(1).to_frame("years_to_phase3"),
    }
    if heuristic is not None:
        h = heuristic[["nctid", "label"]].rename(columns={"label": "heuristic_label"})
        both = labeled.drop(columns=["heuristic_label", "heuristic_reason"], errors="ignore").merge(h, on="nctid", how="left")
        rep["vs_heuristic"] = pd.crosstab(both["label"], both["heuristic_label"].fillna(-1).astype(int)
                                          .map({0: "heuristic 0", 1: "heuristic 1", -1: "heuristic excluded"}),
                                          margins=True)
    cols = ["nctid", "label", "brief_title", "new_drugs", "matched_phase3_nct", "years_to_phase3", "lead_sponsor"]
    pos, neg = labeled[labeled.label == 1], labeled[labeled.label == 0]
    rep["spot_check"] = pd.concat([pos.sample(min(10, len(pos)), random_state=seed),
                                   neg.sample(min(10, len(neg)), random_state=seed)])[cols]
    return rep


def attach_labels(trials: pd.DataFrame, lab: pd.DataFrame, phase: str | None = None) -> pd.DataFrame:
    """Join labels onto trials; drop unlabeled trials and trials without a start date."""
    df = trials.merge(lab, on="nctid").dropna(subset=["label", "start_date"])
    df["label"] = df["label"].astype(int)
    if phase:
        df = df[df.phase == phase]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- label checks
CTO_PHASE2_URL = "https://huggingface.co/datasets/chufangao/CTO/raw/main/phase2_CTO_rf.csv"


def cto_labels(path_or_url: str = CTO_PHASE2_URL) -> pd.DataFrame:
    """Load CTO's Phase 2 labels (Gao et al.) as nctid, cto_label, cto_score_label.

    cto_label:        CTO's `linkage` column (their own phase-linkage label: 1 advanced, 0 not, -1 unknown -> NaN),
                      the closest match to our definition.
    cto_score_label:  `pred_proba >= 0.5`, CTO's aggregated trial-success score (a broader notion of success).
    Falls back to a `label`/`labels` column if the file layout changes. Prints what it used.
    """
    raw = pd.read_csv(path_or_url)
    cols = {c.lower(): c for c in raw.columns}
    id_col = next((cols[c] for c in ("nct_id", "nctid", "nct") if c in cols), None)
    lab_col = next((cols[c] for c in ("linkage", "label", "labels", "outcome") if c in cols), None)
    prob_col = next((cols[c] for c in ("pred_proba", "proba", "prob", "score") if c in cols), None)
    print(f"CTO columns: {list(raw.columns)} -> id={id_col!r}, label={lab_col!r}, score={prob_col!r}")
    if id_col is None or (lab_col is None and prob_col is None):
        raise ValueError("couldn't find the NCT ID and label columns in the CTO file; check the printout above")
    out = pd.DataFrame({"nctid": raw[id_col].astype(str)})
    out["cto_label"] = pd.to_numeric(raw[lab_col], errors="coerce").where(lambda v: v.isin([0, 1])) if lab_col else np.nan
    out["cto_score_label"] = (pd.to_numeric(raw[prob_col], errors="coerce") >= 0.5).astype(float) if prob_col else np.nan
    return out.drop_duplicates("nctid", keep="last")


def agreement(lab: pd.DataFrame, other: pd.DataFrame, other_col: str) -> dict:
    """Overlap size, agreement rate and crosstab between our labels and another label set."""
    both = lab.dropna(subset=["label"])[["nctid", "label"]].merge(other[["nctid", other_col]], on="nctid")
    both = both.dropna(subset=[other_col])
    if both.empty:
        return {"n_overlap": 0, "agreement": float("nan"), "crosstab": pd.DataFrame()}
    return {"n_overlap": int(len(both)),
            "agreement": round(float((both["label"] == both[other_col]).mean()), 3),
            "crosstab": pd.crosstab(both["label"].astype(int).rename("ours"),
                                    both[other_col].astype(int).rename(other_col), margins=True)}


def handcheck_sample(lab: pd.DataFrame, trials: pd.DataFrame, n_pos=15, n_neg=15, n_disagree=10, seed=0):
    """A sheet for manual checking: positives, negatives, and trials where we disagree with the heuristic
    (or CTO) labels. Includes registry links and blank columns for the checker."""
    d = lab.dropna(subset=["label"]).merge(
        trials[["nctid", "brief_title", "lead_sponsor", "overall_status", "start_date", "conditions"]],
        on="nctid", how="left")
    other = "cto_label" if "cto_label" in d else ("heuristic_label" if "heuristic_label" in d else None)
    parts, used = [], set()

    def take(frame, k, why):
        frame = frame[~frame.nctid.isin(used)]
        s = frame.sample(min(k, len(frame)), random_state=seed).assign(why_sampled=why)
        used.update(s.nctid)
        parts.append(s)

    if other:
        take(d[d[other].notna() & (d[other] != d["label"])], n_disagree, f"disagrees with {other}")
    take(d[d.label == 1], n_pos, "positive")
    take(d[d.label == 0], n_neg, "negative")
    out = pd.concat(parts, ignore_index=True)
    out["trial_link"] = "https://clinicaltrials.gov/study/" + out["nctid"]
    out["phase3_link"] = np.where(out["matched_phase3_nct"].notna(),
                                  "https://clinicaltrials.gov/study/" + out["matched_phase3_nct"].astype(str), "")
    out["conditions"] = out["conditions"].map(lambda c: "; ".join(c) if isinstance(c, (list, np.ndarray)) else c)
    out["correct (y/n)"] = ""
    out["error type"] = ""      # e.g. renamed drug, background drug slipped through, wrong cancer, Phase 3 abroad
    out["notes"] = ""
    keep = ["why_sampled", "nctid", "trial_link", "label", other, "brief_title", "conditions", "new_drugs",
            "background_drugs", "matched_phase3_nct", "phase3_link", "years_to_phase3", "lead_sponsor",
            "overall_status", "correct (y/n)", "error type", "notes"]
    return out[[c for c in keep if c and c in out]]
