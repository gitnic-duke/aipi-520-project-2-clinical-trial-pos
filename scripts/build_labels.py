"""Build the Phase 2 -> 3 cohort, labels, label checks and history features.

Writes, into WORK_DIR/labels_v2/ (--out-dir to change; the frozen v1 files at the top of WORK_DIR stay untouched):
  cohort_labels.parquet      nctid, label, label_source, label_reason, matched_phase3_nct, matched_condition, years_to_phase3,
                             new_drugs, background_drugs, is_phase12, heuristic_label, heuristic_reason,
                             cto_label (if the CTO file could be loaded)
  history_features.parquet   nctid + history counts (see trialpos/history.py)
  label_report/              funnel.csv, reasons.csv, by_start_year.csv, by_status.csv, years_to_phase3.csv, vs_heuristic.csv,
                             background_comparison.csv, spot_check.csv, vs_cto.csv, vs_cto_score.csv,
                             handcheck.csv, history_summary.csv, drug_aliases.csv, summary.json,
                             v1_vs_this_transitions.csv, v1_vs_this_changed.csv (if the frozen v1 labels are in WORK_DIR)

Usage (repo root):
  python scripts/build_labels.py --work-dir /content/drive/MyDrive/trial_work     # writes to trial_work/labels_v2/
  python scripts/build_labels.py --work-dir /tmp/x --source synthetic --no-cto     # smoke test
  --cto PATH_OR_URL  use a local copy of CTO's phase 2 CSV (default: download from Hugging Face)
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from trialpos import data, history as H, labels as L


def snapshot_date(work, source="api"):
    """Date of the data snapshot: when the raw API download was last written (else the parsed cache, else today).

    The 7-year window must end on the day the data was downloaded, not on the day the labels are built:
    a Phase 3 registered after the download can't be in the data.
    """
    for pattern in ["api_studies*.jsonl.gz", "api_studies.state.json", f"trials_{source}_v2.pkl", f"trials_{source}.pkl"]:
        files = sorted(work.glob(pattern))
        if files:
            newest = max(files, key=lambda f: f.stat().st_mtime)
            return pd.Timestamp(datetime.fromtimestamp(newest.stat().st_mtime)).normalize(), newest.name
    return pd.Timestamp.today().normalize(), "today (no snapshot file found)"


def build(work_dir, source="api", background="any_oncology", horizon_years=7, cto=L.CTO_PHASE2_URL, write=True,
          as_of=None, out_dir=None):
    """out_dir: where to write the labels, history features and label_report/ (default: work_dir/labels_<version>,
    so the frozen v1 files at the top of work_dir are never overwritten)."""
    work = Path(work_dir)
    out_dir = Path(out_dir) if out_dir else work / f"labels_{L.LABEL_VERSION}"
    trials = data.load_trials(work, source=source)
    if as_of is None:
        as_of, from_file = snapshot_date(work, source)
        print(f"snapshot date {as_of.date()} (from {from_file})")
    as_of = pd.Timestamp(as_of)
    co, funnel = L.cohort(trials, horizon_years=horizon_years, as_of=as_of, return_funnel=True)
    alias = L.build_alias_map(trials)
    known = ["lbh589", "rad001", "zd6474", "pci32765", "erbitux", "abraxane", "130nmalbuminboundpaclitaxel"]
    print(f"\nlearned {len(alias)} drug-name aliases; examples:", {k: alias.get(k) for k in known})
    lab = L.progression_labels(trials, cohort_df=co, background=background, horizon_years=horizon_years, alias=alias)

    heur = L.heuristic_labels(trials)
    lab = lab.merge(heur.rename(columns={"label": "heuristic_label", "label_reason": "heuristic_reason"}),
                    on="nctid", how="left")
    rep = L.label_report(trials, lab, heuristic=heur)

    other = "condition" if background == "any_oncology" else "any_oncology"
    alt = L.progression_labels(trials, cohort_df=co, background=other, horizon_years=horizon_years, alias=alias)
    bg_cmp = pd.DataFrame([
        {"background_rule": background + " (used)", "n_labeled": int(lab.label.notna().sum()),
         "success_rate": round(float(lab.label.mean()), 3)},
        {"background_rule": other, "n_labeled": int(alt.label.notna().sum()),
         "success_rate": round(float(alt.label.mean()), 3)},
    ])

    print("\nCohort funnel:\n", funnel.to_string(index=False))
    print("\nLabel reasons:\n", rep["reasons"].to_string())
    print(f"\n{rep['n_labeled']} labeled trials, base rate {rep['base_rate']}")
    print("\nBy start year:\n", rep["by_start_year"].to_string())
    print("\nPhase 1/2 vs Phase 2:\n", rep["by_phase12"].to_string())
    print("\nYears from Phase 2 start to first matching Phase 3 (positives):\n", rep["years_to_phase3"].to_string())
    print("\nVs Daniel's rule-based labels (rows = progression label):\n", rep["vs_heuristic"].to_string())
    print("\nBackground-drug rule comparison:\n", bg_cmp.to_string(index=False))
    labeled = lab[lab.label.notna()]
    print("\nTop 'new drugs' among positives (check for non-drugs):\n",
          labeled[labeled.label == 1].new_drugs.str.split("; ").explode().value_counts().head(25).to_string())

    # agreement with CTO's automatically generated labels (Gao et al.)
    vs_cto = vs_cto_score = None
    if cto:
        try:
            cto_df = L.cto_labels(cto)
            lab = lab.merge(cto_df, on="nctid", how="left")
            vs_cto = L.agreement(lab, cto_df, "cto_label")
            vs_cto_score = L.agreement(lab, cto_df, "cto_score_label")
            print(f"\nVs CTO linkage labels (their Phase 2 -> 3 matching): {vs_cto['n_overlap']} trials in both, "
                  f"agreement {vs_cto['agreement']}")
            print(vs_cto["crosstab"].to_string())
            print(f"\nVs CTO trial-success score (pred_proba >= 0.5): {vs_cto_score['n_overlap']} trials, "
                  f"agreement {vs_cto_score['agreement']}")
        except Exception as e:                       # no network, file moved, columns changed
            print(f"\n[CTO comparison skipped: {e}]")

    # sheet for manual checking, and history features for modeling
    sheet = L.handcheck_sample(lab, trials)
    hist = H.history_features(trials, co, lab, alias=alias)
    hist_l = hist[hist.nctid.isin(labeled.nctid)]
    hist_summary = hist_l.drop(columns="nctid").describe(percentiles=[.5, .9]).T.round(1)
    print("\nHistory features (labeled trials):\n", hist_summary.to_string())

    # what changed vs the frozen v1 labels, if they are in the work folder
    cmp = None
    old_file = work / "cohort_labels.parquet"
    if old_file.exists() and out_dir.resolve() != work.resolve():
        try:
            cmp = L.compare_versions(trials, pd.read_parquet(old_file), lab)
            print("\nFrozen v1 -> this version (rows = v1, columns = this version):\n", cmp["transitions"].to_string())
            print("\nSummary:", json.dumps(cmp["summary"], indent=1))
            print("\nv1 positives that changed (first 25):\n",
                  cmp["changed"][cmp["changed"].old == "advanced"][["nctid", "new", "why_left_cohort", "old_new_drugs",
                                                                   "new_new_drugs"]].head(25).to_string(index=False))
        except Exception as e:
            print(f"\n[v1 comparison skipped: {e}]")
    if labeled["matched_condition"].notna().any():
        print("\nShared condition terms behind positives (check for broad ones):\n",
              labeled[labeled.label == 1].matched_condition.str.split("; ").explode().value_counts().head(20).to_string())

    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "cohort_labels.parquet"
        try:
            lab.to_parquet(out, index=False)
        except ImportError:                      # no pyarrow: fall back to CSV
            out = out.with_suffix(".csv"); lab.to_csv(out, index=False)
        rdir = out_dir / "label_report"; rdir.mkdir(exist_ok=True)
        if cmp is not None:
            cmp["transitions"].to_csv(rdir / "v1_vs_this_transitions.csv")
            cmp["changed"].to_csv(rdir / "v1_vs_this_changed.csv", index=False)
        funnel.to_csv(rdir / "funnel.csv", index=False)
        rep["reasons"].to_csv(rdir / "reasons.csv")
        rep["by_start_year"].to_csv(rdir / "by_start_year.csv")
        rep["by_status"].to_csv(rdir / "by_status.csv")
        rep["years_to_phase3"].to_csv(rdir / "years_to_phase3.csv")
        rep["vs_heuristic"].to_csv(rdir / "vs_heuristic.csv")
        bg_cmp.to_csv(rdir / "background_comparison.csv", index=False)
        rep["spot_check"].to_csv(rdir / "spot_check.csv", index=False)
        sheet.to_csv(rdir / "handcheck.csv", index=False)
        hist_summary.to_csv(rdir / "history_summary.csv")
        if vs_cto is not None and vs_cto["n_overlap"]:
            vs_cto["crosstab"].to_csv(rdir / "vs_cto.csv")
        if vs_cto_score is not None and vs_cto_score["n_overlap"]:
            vs_cto_score["crosstab"].to_csv(rdir / "vs_cto_score.csv")
        pd.Series(alias, name="mesh_term").rename_axis("name").to_csv(rdir / "drug_aliases.csv")
        hout = out_dir / "history_features.parquet"
        try:
            hist.to_parquet(hout, index=False)
        except ImportError:
            hout = hout.with_suffix(".csv"); hist.to_csv(hout, index=False)
        summary = {"n_cohort": int(len(co)), "n_labeled": rep["n_labeled"], "base_rate": rep["base_rate"],
                   "background_rule": background,
                   "horizon_years": horizon_years, "snapshot_date": str(as_of.date()),
                   "label_version": L.LABEL_VERSION, "v1_comparison": cmp["summary"] if cmp else None,
                   "cto_overlap": vs_cto["n_overlap"] if vs_cto else None,
                   "cto_agreement": vs_cto["agreement"] if vs_cto else None,
                   "cto_score_agreement": vs_cto_score["agreement"] if vs_cto_score else None}
        with open(rdir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwrote {out}, {hout} and {rdir}/")
    return lab, rep, funnel, hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--source", default="api", choices=["api", "synthetic", "zip", "folder"])
    ap.add_argument("--background", default="any_oncology", choices=["any_oncology", "condition"])
    ap.add_argument("--horizon", type=float, default=7, help="years a drug has to reach Phase 3 (0 = no limit)")
    ap.add_argument("--cto", default=L.CTO_PHASE2_URL, help="CTO phase 2 CSV path or URL")
    ap.add_argument("--no-cto", action="store_true", help="skip the CTO comparison")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: <work-dir>/labels_v2; the frozen files in <work-dir> are never touched)")
    ap.add_argument("--as-of", default=None,
                    help="snapshot date YYYY-MM-DD (default: when the raw download was last written)")
    a = ap.parse_args()
    build(a.work_dir, source=a.source, background=a.background, horizon_years=a.horizon or None,
          cto=None if a.no_cto else a.cto, as_of=a.as_of, out_dir=a.out_dir)
