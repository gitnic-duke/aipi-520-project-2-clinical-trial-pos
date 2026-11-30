"""
Data: download, parse and cache ClinicalTrials.gov records.

Moved from Daniel's notebook (trial_success_prediction_v4.ipynb), sections 1 and 4.

  load_trials(work_dir, source="api")  -> one flat DataFrame row per interventional Phase 1-3 trial,
                                          cached as trials_<source>_v2.pkl in work_dir.
  fetch_studies(out_path)              -> resumable API v2 download into gzipped JSON-lines part files.
  json2record(study) / root2record(xml) -> the same flat dict from API JSON or legacy XML.

Changes from the notebook (behavior otherwise unchanged):
  * json2record also keeps condition and intervention MeSH ancestors and the primary
    completion date (needed for the Phase 2 -> 3 labels). The cache file is versioned
    (_v2) so it never overwrites the notebook's trials_api.pkl.
  * Config is passed as arguments instead of notebook globals.

Legacy XML notes (from the notebook):
  * BUG FIX vs the course notebook's `xmlfile2results`: `intervention_data` was built but never
    appended, so `interventions` was always empty.
  * Adds sponsor agency_class, countries, number_of_arms, results_first_posted and the
    p-values reported for PRIMARY outcomes (used for labeling).
"""

import glob
import gzip
import json
import re
import time
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

# ---------------------------------------------------------------- legacy XML parser
def _txt(root, path, default=""):
    el = root.find(path)
    if el is None or el.text is None:
        return default
    return el.text.strip()


def _parse_date(s: str):
    """'March 2017' / 'March 15, 2017' -> Timestamp (NaT if unparseable)."""
    if not s:
        return pd.NaT
    return pd.to_datetime(s, errors="coerce", format="mixed")


_PVAL_RE = re.compile(r"([<>=≤≥]*)\s*([0-9]*\.?[0-9]+(?:[eE]-?\d+)?)")


def parse_p_value(s: str):
    """'<0.001' -> 0.001, '0.03' -> 0.03, '>0.05' -> 0.05 (flagged by caller), junk -> None."""
    if not s:
        return None
    m = _PVAL_RE.search(s.replace(",", "."))
    if not m:
        return None
    try:
        v = float(m.group(2))
    except ValueError:
        return None
    return v if 0 <= v <= 1 else None


def primary_outcome_pvalues(root):
    """All p-values from statistical analyses of PRIMARY outcomes in the results section."""
    pvals = []
    for outcome in root.findall("clinical_results/outcome_list/outcome"):
        if _txt(outcome, "type").lower() != "primary":
            continue
        for analysis in outcome.findall("analysis_list/analysis"):
            p = parse_p_value(_txt(analysis, "p_value"))
            if p is not None:
                pvals.append(p)
    return pvals


def xmlfile2record(xml_file) -> dict:
    """Parse one XML file (path or file object)."""
    return root2record(ET.parse(xml_file).getroot())


def root2record(root) -> dict:

    interventions = []
    for iv in root.findall("intervention"):
        interventions.append({
            "type": _txt(iv, "intervention_type"),
            "name": _txt(iv, "intervention_name"),
        })  # <- the append the notebook is missing

    sdi = root.find("study_design_info")
    design = {c.tag: (c.text or "").strip() for c in sdi} if sdi is not None else {}
    ov = root.find("oversight_info")
    oversight = {c.tag: (c.text or "").strip() for c in ov} if ov is not None else {}

    enr = root.find("enrollment")
    pvals = primary_outcome_pvalues(root)

    return {
        "nctid": _txt(root, "id_info/nct_id"),
        "brief_title": _txt(root, "brief_title"),
        "official_title": _txt(root, "official_title"),
        "brief_summary": _txt(root, "brief_summary/textblock"),
        "study_type": _txt(root, "study_type"),
        "phase": _txt(root, "phase"),
        "overall_status": _txt(root, "overall_status"),
        "why_stopped": _txt(root, "why_stopped"),
        "start_date": _parse_date(_txt(root, "start_date")),
        "completion_date": _parse_date(_txt(root, "completion_date") or _txt(root, "primary_completion_date")),
        "primary_completion_date": _parse_date(_txt(root, "primary_completion_date") or _txt(root, "completion_date")),
        "results_first_posted": _parse_date(_txt(root, "results_first_posted")),
        "lead_sponsor": _txt(root, "sponsors/lead_sponsor/agency"),
        "sponsor_class": _txt(root, "sponsors/lead_sponsor/agency_class"),
        "n_collaborators": len(root.findall("sponsors/collaborator")),
        "enrollment": pd.to_numeric(enr.text if enr is not None else None, errors="coerce"),
        "enrollment_type": enr.get("type", "") if enr is not None else "",
        "number_of_arms": pd.to_numeric(_txt(root, "number_of_arms") or None, errors="coerce"),
        "allocation": design.get("allocation", ""),
        "intervention_model": design.get("intervention_model", ""),
        "primary_purpose": design.get("primary_purpose", ""),
        "masking": design.get("masking", ""),
        "has_dmc": oversight.get("has_dmc", ""),
        "is_fda_regulated_drug": oversight.get("is_fda_regulated_drug", ""),
        "interventions": interventions,
        "intervention_types": sorted({i["type"] for i in interventions if i["type"]}),
        "intervention_names": [i["name"] for i in interventions if i["name"]],
        "intervention_mesh_terms": [t.text.strip() for t in root.findall("intervention_browse/mesh_term") if t.text],
        "conditions": [c.text.strip() for c in root.findall("condition") if c.text],
        "conditions_mesh_terms": [t.text.strip() for t in root.findall("condition_browse/mesh_term") if t.text],
        "condition_ancestors": [],      # not in legacy XML
        "intervention_ancestors": [],   # not in legacy XML
        "keywords": [k.text.strip() for k in root.findall("keyword") if k.text],
        "criteria": _txt(root, "eligibility/criteria/textblock"),
        "gender": _txt(root, "eligibility/gender"),
        "minimum_age": _txt(root, "eligibility/minimum_age"),
        "maximum_age": _txt(root, "eligibility/maximum_age"),
        "healthy_volunteers": _txt(root, "eligibility/healthy_volunteers"),
        "n_primary_outcomes": len(root.findall("primary_outcome")),
        "n_secondary_outcomes": len(root.findall("secondary_outcome")),
        "n_locations": len(root.findall("location")),
        "countries": [c.text.strip() for c in root.findall("location_countries/country") if c.text],
        "has_results": root.find("clinical_results") is not None,
        "primary_pvalues": pvals,
    }



# ---------------------------------------------------------------- API v2 (JSON)
API = "https://clinicaltrials.gov/api/v2/studies"
PHASE_FILTER = ("AREA[StudyType]INTERVENTIONAL AND "
                "(AREA[Phase]PHASE1 OR AREA[Phase]PHASE2 OR AREA[Phase]PHASE3)")


class PaginationExpired(Exception):
    """The API's page tokens stop working when the database is updated (daily), or after a long pause."""


def _get(requests, params):
    for attempt in range(5):
        try:
            r = requests.get(API, params=params, timeout=120,
                             headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0 (course project)"})
            if r.status_code == 400 and "paginat" in r.text.lower():
                raise PaginationExpired(r.text[:200])
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json()
        except PaginationExpired:
            raise
        except Exception as e:
            wait = 5 * (attempt + 1)
            print(f"\n  request failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("ClinicalTrials.gov API kept failing (see messages above). Rerun later to resume.")


def fetch_studies(out_path, page_size=1000, max_pages=None, sleep=0.3):
    """Download studies page by page into a .jsonl.gz file. Rerun to resume; it does nothing once complete.

    Tries the server-side filter (interventional Phase 1-3) first. If that returns 0 studies,
    it falls back to downloading every study and filtering locally (bigger download, same result).
    """
    import requests  # only needed for downloading

    out_path = Path(out_path)
    state_path = out_path.with_suffix(".state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"token": None, "pages": 0, "n": 0}
    if state.get("done") and state.get("n", 0) > 0:
        print(f"already complete: {state['n']} studies in {out_path}")
        return out_path
    if state.get("n", 0) == 0:              # fresh start (or a previous empty attempt): start clean
        for p in _all_files(out_path):
            Path(p).unlink(missing_ok=True)
        state = {"token": None, "pages": 0, "n": 0}

    params = {"format": "json", "pageSize": page_size, "countTotal": "true"}
    if state.get("filter", True):
        params["filter.advanced"] = PHASE_FILTER
        if state["n"] == 0:
            probe = _get(requests, {**params, "pageSize": 1})
            print(f"server-side filter matches {probe.get('totalCount')} studies")
            if not probe.get("studies"):
                print("filter returned nothing -> falling back to downloading ALL studies and filtering locally")
                params.pop("filter.advanced")
                state["filter"] = False

    # IDs already on disk, so a restart from page 1 skips them instead of saving them twice
    seen = set()
    if _all_files(out_path) and state["n"] > 0:
        for s in iter_studies(out_path):
            seen.add(_nct(s))
        state["n"] = len(seen)
        print(f"resuming: {len(seen)} studies already downloaded")

    restarts = 0
    # each run writes its own part file, so a crash mid-write can only damage the tail of that part
    part = _part_path(out_path, len(_all_files(out_path)))
    with gzip.open(part, "wt", encoding="utf-8") as f:
        while True:
            if state["token"]:
                params["pageToken"] = state["token"]
            else:
                params.pop("pageToken", None)
            try:
                data = _get(requests, params)
            except PaginationExpired:
                restarts += 1
                if restarts > 5:
                    raise RuntimeError("The API kept expiring the page tokens. Wait a few hours and rerun; "
                                       "everything downloaded so far is kept.")
                print(f"\n  the API's page token expired (the registry was updated, or the download was paused)."
                      f"\n  restarting from page 1 and skipping the {len(seen)} studies already saved ...")
                state["token"] = None
                state_path.write_text(json.dumps(state))
                continue
            studies = data.get("studies", [])
            if state["n"] == 0 and not studies:
                raise RuntimeError(f"The API returned no studies. Response started with: {json.dumps(data)[:300]}")
            for s in studies:
                k = _nct(s)
                if k in seen:
                    continue
                seen.add(k)
                f.write(json.dumps(s) + "\n")
            state["n"] = len(seen)
            state["pages"] += 1
            state["token"] = data.get("nextPageToken")
            state["total"] = data.get("totalCount", state.get("total"))
            f.flush()
            state_path.write_text(json.dumps(state))
            print(f"  downloaded {state['n']}/{state['total'] or '?'} studies", end="\r")
            if not state["token"] or (max_pages and state["pages"] >= max_pages):
                break
            time.sleep(sleep)
    if not state["token"]:
        state["done"] = True
        state_path.write_text(json.dumps(state))
    print(f"\nsaved {state['n']} studies -> {out_path}")
    return out_path


def _nct(study):
    return ((study.get("protocolSection") or {}).get("identificationModule") or {}).get("nctId") or json.dumps(study)[:200]


def _part_path(out_path, i):
    out_path = Path(out_path)
    return out_path.with_name(out_path.name.replace(".jsonl.gz", "") + f".part{i:03d}.jsonl.gz")


def _all_files(out_path):
    """The main file (written by older versions of this code) plus all part files, in order."""
    out_path = Path(out_path)
    parts = sorted(glob.glob(str(out_path.with_name(out_path.name.replace(".jsonl.gz", "") + ".part*.jsonl.gz"))))
    return ([str(out_path)] if out_path.exists() else []) + parts


def iter_studies(path):
    """Yield studies from all downloaded files. A file cut off by a crash keeps everything before the cut."""
    for fp in _all_files(path):
        try:
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            continue
        except (EOFError, zlib.error, gzip.BadGzipFile, OSError):
            continue


# ---- value normalization: API enums -> legacy XML strings ----
_PHASE = {"EARLY_PHASE1": "Early Phase 1", "PHASE1": "Phase 1", "PHASE2": "Phase 2",
          "PHASE3": "Phase 3", "PHASE4": "Phase 4"}
_STATUS = {"UNKNOWN": "Unknown status", "ACTIVE_NOT_RECRUITING": "Active, not recruiting",
           "ENROLLING_BY_INVITATION": "Enrolling by invitation"}
_SPONSOR = {"INDUSTRY": "Industry", "NIH": "NIH", "FED": "U.S. Fed", "OTHER_GOV": "Other",
            "OTHER": "Other", "INDIV": "Other", "NETWORK": "Other", "AMBIG": "Other", "UNKNOWN": "Other"}
_ALLOC = {"RANDOMIZED": "Randomized", "NON_RANDOMIZED": "Non-Randomized", "NA": "N/A"}


def _title(s):
    return s.replace("_", " ").title() if isinstance(s, str) else ""


def _yesno(b):
    return "" if b is None else ("Yes" if b else "No")


def _date(d):
    return pd.to_datetime((d or {}).get("date"), errors="coerce")


def json2record(study: dict) -> dict:
    ps = study.get("protocolSection", {})
    g = lambda mod: ps.get(mod, {}) or {}
    ident, status, spons = g("identificationModule"), g("statusModule"), g("sponsorCollaboratorsModule")
    desc, cond, design = g("descriptionModule"), g("conditionsModule"), g("designModule")
    arms, outc, elig = g("armsInterventionsModule"), g("outcomesModule"), g("eligibilityModule")
    locs, overs = g("contactsLocationsModule"), g("oversightModule")
    derived = study.get("derivedSection", {}) or {}
    dinfo = design.get("designInfo", {}) or {}
    mask = dinfo.get("maskingInfo", {}) or {}
    enr = design.get("enrollmentInfo", {}) or {}

    phases = sorted(p for p in (design.get("phases") or []) if p in _PHASE)
    phase = "/".join(_PHASE[p] for p in phases)
    st = status.get("overallStatus", "")
    masking = mask.get("masking", "")
    if masking == "NONE":
        masking_s = "None (Open Label)"
    elif masking:
        who = ", ".join(_title(w) for w in mask.get("whoMasked", []) or [])
        masking_s = _title(masking) + (f" ({who})" if who else "")
    else:
        masking_s = ""

    interventions = [{"type": _title(i.get("type", "")), "name": i.get("name", "")}
                     for i in arms.get("interventions", []) or []]

    pvals = []
    for om in ((study.get("resultsSection", {}) or {}).get("outcomeMeasuresModule", {}) or {}).get("outcomeMeasures", []) or []:
        if om.get("type") != "PRIMARY":
            continue
        for an in om.get("analyses", []) or []:
            p = parse_p_value(an.get("pValue", ""))
            if p is not None:
                pvals.append(p)

    hv = elig.get("healthyVolunteers")
    locations = locs.get("locations", []) or []
    enr_type = enr.get("type", "")
    return {
        "nctid": ident.get("nctId", ""),
        "brief_title": ident.get("briefTitle", ""),
        "official_title": ident.get("officialTitle", ""),
        "brief_summary": desc.get("briefSummary", ""),
        "study_type": _title(design.get("studyType", "")),
        "phase": phase,
        "overall_status": _STATUS.get(st, _title(st)),
        "why_stopped": status.get("whyStopped", ""),
        "start_date": _date(status.get("startDateStruct")),
        "completion_date": _date(status.get("completionDateStruct") or status.get("primaryCompletionDateStruct")),
        "primary_completion_date": _date(status.get("primaryCompletionDateStruct") or status.get("completionDateStruct")),
        "results_first_posted": _date(status.get("resultsFirstPostDateStruct")),
        "lead_sponsor": (spons.get("leadSponsor") or {}).get("name", ""),
        "sponsor_class": _SPONSOR.get((spons.get("leadSponsor") or {}).get("class", ""), "Other"),
        "n_collaborators": len(spons.get("collaborators", []) or []),
        "enrollment": pd.to_numeric(enr.get("count"), errors="coerce"),
        "enrollment_type": {"ACTUAL": "Actual", "ESTIMATED": "Anticipated"}.get(enr_type, _title(enr_type)),
        "number_of_arms": len(arms.get("armGroups", []) or []) or float("nan"),
        "allocation": _ALLOC.get(dinfo.get("allocation", ""), _title(dinfo.get("allocation", ""))),
        "intervention_model": _title(dinfo.get("interventionModel", "")),
        "primary_purpose": _title(dinfo.get("primaryPurpose", "")),
        "masking": masking_s,
        "has_dmc": _yesno(overs.get("oversightHasDmc")),
        "is_fda_regulated_drug": _yesno(overs.get("isFdaRegulatedDrug")),
        "interventions": interventions,
        "intervention_types": sorted({i["type"] for i in interventions if i["type"]}),
        "intervention_names": [i["name"] for i in interventions if i["name"]],
        "intervention_mesh_terms": [m.get("term", "") for m in ((derived.get("interventionBrowseModule") or {}).get("meshes") or [])],
        "conditions": cond.get("conditions", []) or [],
        "conditions_mesh_terms": [m.get("term", "") for m in ((derived.get("conditionBrowseModule") or {}).get("meshes") or [])],
        # NEW: MeSH ancestors, e.g. "Neoplasms" for any cancer condition (used for the oncology cohort)
        "condition_ancestors": [m.get("term", "") for m in ((derived.get("conditionBrowseModule") or {}).get("ancestors") or [])],
        "intervention_ancestors": [m.get("term", "") for m in ((derived.get("interventionBrowseModule") or {}).get("ancestors") or [])],
        "keywords": cond.get("keywords", []) or [],
        "criteria": elig.get("eligibilityCriteria", ""),
        "gender": _title(elig.get("sex", "")),
        "minimum_age": elig.get("minimumAge", ""),
        "maximum_age": elig.get("maximumAge", ""),
        "healthy_volunteers": "" if hv is None else ("Accepts Healthy Volunteers" if hv else "No"),
        "n_primary_outcomes": len(outc.get("primaryOutcomes", []) or []),
        "n_secondary_outcomes": len(outc.get("secondaryOutcomes", []) or []),
        "n_locations": len(locations),
        "countries": sorted({l.get("country") for l in locations if l.get("country")}),
        "has_results": bool(study.get("hasResults")),
        "primary_pvalues": pvals,
    }



# ---------------------------------------------------------------- parsing + cached loading
KEEP_PHASES = {"Phase 1", "Phase 1/Phase 2", "Phase 2", "Phase 2/Phase 3", "Phase 3"}


def _keep(rec):
    return rec if rec and rec["study_type"] == "Interventional" and rec["phase"] in KEEP_PHASES else None


def _from_bytes(b):
    try:
        return _keep(root2record(ET.fromstring(b)))
    except Exception:
        return None


def _from_path(p):
    try:
        return _keep(xmlfile2record(p))
    except Exception:
        return None


def parse_zip(zip_path, batch=5000):
    """Read XML members straight from the ZIP in batches (no unzipping, bounded memory)."""
    recs = []
    with zipfile.ZipFile(zip_path) as zf, Pool() as pool:
        names = [n for n in zf.namelist() if n.endswith(".xml") and "/NCT" in "/" + n]
        print(f"{len(names)} XML files in zip")
        for i in range(0, len(names), batch):
            blobs = [zf.read(n) for n in names[i:i + batch]]
            recs += [r for r in pool.map(_from_bytes, blobs, chunksize=200) if r]
            print(f"  parsed {min(i + batch, len(names))}/{len(names)}, kept {len(recs)}", end="\r")
    print()
    return recs


def parse_paths(paths):
    with Pool() as pool:
        return [r for r in pool.map(_from_path, paths, chunksize=200) if r]


def parse_api(api_path):
    """Parse every downloaded API study into flat records, keeping interventional Phase 1-3."""
    recs, n_raw, raw_types, raw_phases = [], 0, {}, {}
    for s_ in iter_studies(api_path):
        n_raw += 1
        r_ = json2record(s_)
        raw_types[r_["study_type"]] = raw_types.get(r_["study_type"], 0) + 1
        raw_phases[r_["phase"]] = raw_phases.get(r_["phase"], 0) + 1
        if _keep(r_):
            recs.append(r_)
    print(f"{n_raw} studies in the download")
    print("  study types:", dict(sorted(raw_types.items(), key=lambda kv: -kv[1])[:6]))
    print("  phases:     ", dict(sorted(raw_phases.items(), key=lambda kv: -kv[1])[:8]))
    return recs


def load_trials(work_dir, source="api", api_file="api_studies.jsonl.gz",
                zip_path="raw_data/AllPublicXML.zip", xml_folder="raw_data",
                n_synthetic=3000, cache_version="v2", rebuild_cache=False):
    """Load the parsed trials table, building and caching it on first use.

    source: "api" (real data; downloads or resumes into work_dir, no-op when complete),
            "synthetic" (fake trials for smoke tests), "zip" or "folder" (legacy XML).
    The cache is work_dir/trials_<source>_<cache_version>.pkl, so it never overwrites the
    notebook's trials_<source>.pkl. rebuild_cache=True re-parses from the raw download but
    never deletes the download itself (the shared Drive folder stays safe).
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache = work / f"trials_{source}_{cache_version}.pkl"
    if cache.exists() and not rebuild_cache:
        trials = pd.read_pickle(cache)
        if len(trials) > 0:
            print(f"loaded {len(trials)} trials from cache {cache}")
            return trials

    if source == "synthetic":
        from .synthetic import make_fixtures
        recs = parse_paths(make_fixtures(n_synthetic, work / "fixtures"))
    elif source == "api":
        recs = parse_api(fetch_studies(work / api_file))   # resumes / no-op if already complete
    elif source == "zip":
        recs = parse_zip(zip_path)
    elif source == "folder":
        recs = parse_paths(sorted(glob.glob(f"{xml_folder}/**/NCT*.xml", recursive=True)))
    else:
        raise ValueError(f"unknown source {source!r}")

    trials = pd.DataFrame(recs).drop_duplicates("nctid").reset_index(drop=True) if recs else pd.DataFrame()
    if trials.empty:
        raise RuntimeError("0 trials were kept, so nothing was saved. Check the printout above.")
    trials.to_pickle(cache)
    print(f"kept {len(trials)} interventional phase 1-3 trials -> {cache}")
    return trials
