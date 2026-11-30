"""
Features. Moved from Daniel's notebook, section 3 (build_features unchanged) and
section 6 (encode).

Feature engineering. Everything here must be knowable at trial START, otherwise
the model learns the outcome from its own footprint (leakage).

Deliberately NOT used as features (they leak the label):
  overall_status, why_stopped, completion_date, results_first_posted,
  has_results, primary_pvalues
  enrollment when enrollment_type == "Actual"  <- terminated trials report the
      small number they actually enrolled; completed ones report the full number.
      Kept only behind a flag (`use_enrollment`) so you can show the leak as an
      ablation in your presentation.
"""

import re

import numpy as np
import pandas as pd

PHASE_MAP = {"Early Phase 1": 0.5, "Phase 1": 1, "Phase 1/Phase 2": 1.5,
             "Phase 2": 2, "Phase 2/Phase 3": 2.5, "Phase 3": 3, "Phase 4": 4}

CATEGORICAL = ["phase", "sponsor_class", "allocation", "intervention_model",
               "primary_purpose", "masking_level", "gender", "healthy_volunteers",
               "has_dmc", "is_fda_regulated_drug"]



def _age_years(s: str):
    if not s or s.upper() == "N/A":
        return np.nan
    m = re.match(r"(\d+\.?\d*)\s*(year|month|week|day|hour|minute)", s.lower())
    if not m:
        return np.nan
    v, unit = float(m.group(1)), m.group(2)
    return v / {"year": 1, "month": 12, "week": 52, "day": 365, "hour": 8760, "minute": 525600}[unit]


def _split_criteria(text: str):
    t = (text or "").lower()
    parts = re.split(r"exclusion criteria", t, maxsplit=1)
    inc, exc = parts[0], parts[1] if len(parts) > 1 else ""
    count = lambda s: len(re.findall(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+", s))
    return count(inc), count(exc)


def _masking_level(s: str):
    s = (s or "").lower()
    if not s or s.startswith("none"):
        return "none"
    if s.startswith("single"):
        return "single"
    if s.startswith("double"):
        return "double"
    if s.startswith(("triple", "quadruple")):
        return "triple+"
    return "single"   # old records sometimes just say e.g. "Participant"


def build_features(df: pd.DataFrame, top_mesh: list[str] | None = None,
                   use_enrollment: bool = False, n_mesh: int = 30):
    """Return (X DataFrame, list of numeric cols, list of categorical cols, top_mesh used).

    Only hand-built tabular features (counts, flags, categories), so every model from class
    can use them once categoricals are one-hot encoded (see encode() in train.py).
    """
    X = pd.DataFrame(index=df.index)
    X["phase_num"] = df["phase"].map(PHASE_MAP)
    X["start_year"] = df["start_date"].dt.year
    X["n_collaborators"] = df["n_collaborators"]
    X["number_of_arms"] = df["number_of_arms"]
    X["n_interventions"] = df["interventions"].map(len)
    X["n_conditions"] = df["conditions"].map(len)
    X["n_primary_outcomes"] = df["n_primary_outcomes"]
    X["n_secondary_outcomes"] = df["n_secondary_outcomes"]
    X["log_n_locations"] = np.log1p(df["n_locations"])
    X["n_countries"] = df["countries"].map(len)
    X["has_us_site"] = df["countries"].map(lambda c: int("United States" in c))
    X["min_age_y"] = df["minimum_age"].map(_age_years)
    X["max_age_y"] = df["maximum_age"].map(_age_years)
    X["criteria_len_words"] = df["criteria"].str.split().str.len().fillna(0)
    inc_exc = df["criteria"].map(_split_criteria)
    X["n_inclusion"] = inc_exc.map(lambda t: t[0])
    X["n_exclusion"] = inc_exc.map(lambda t: t[1])
    X["has_placebo"] = (df["brief_title"] + " " + df["brief_summary"]).str.contains("placebo", case=False).astype(int)
    for t in ["Drug", "Biological", "Device", "Procedure", "Behavioral", "Other"]:
        X[f"iv_{t.lower()}"] = df["intervention_types"].map(lambda L, t=t: int(t in L))
    if use_enrollment:
        X["log_enrollment"] = np.log1p(df["enrollment"])

    # top MeSH condition terms as multi-hot (vocab fixed on TRAIN to avoid peeking)
    if top_mesh is None:
        top_mesh = df["conditions_mesh_terms"].explode().value_counts().head(n_mesh).index.tolist()
    for term in top_mesh:
        slug = re.sub(r"\W+", "_", term.lower())
        X["mesh_" + slug] =df["conditions_mesh_terms"].map(lambda L, t=term: int(t in L))

    numeric = list(X.columns)

    cat = df[["phase", "sponsor_class", "allocation", "intervention_model", "primary_purpose",
              "gender", "healthy_volunteers", "has_dmc", "is_fda_regulated_drug"]].copy()
    cat["masking_level"] = df["masking"].map(_masking_level)
    for c in CATEGORICAL:
        X[c] = cat[c].replace("", "missing").fillna("missing").astype(str)

    return X, numeric, CATEGORICAL, top_mesh



def encode(X_train, X_test, num, cat):
    """Fill numeric NaNs with TRAIN medians; one-hot categoricals using TRAIN columns only."""
    med = X_train[num].median()
    tr_num, te_num = X_train[num].fillna(med), X_test[num].fillna(med)
    tr_cat = pd.get_dummies(X_train[cat], dtype=int)
    te_cat = pd.get_dummies(X_test[cat], dtype=int).reindex(columns=tr_cat.columns, fill_value=0)
    return pd.concat([tr_num, tr_cat], axis=1), pd.concat([te_num, te_cat], axis=1)
