"""Build the Phase 2 -> 3 cohort and labels (PR 3).

Writes, into WORK_DIR (the shared Drive folder):
  cohort_labels.parquet      nctid, label, label_source, label_reason, matched_phase3_nct, years_to_phase3,
                             new_drugs, background_drugs, is_phase12, heuristic_label, heuristic_reason
  label_report/              funnel.csv, reasons.csv, by_start_year.csv, by_status.csv, years_to_phase3.csv, vs_heuristic.csv,
                             background_comparison.csv, spot_check.csv, summary.json

Usage (repo root):
  python scripts/build_labels.py --work-dir /content/drive/MyDrive/trial_work
  python scripts/build_labels.py --work-dir /tmp/x --source synthetic      # smoke test
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from trialpos import data, labels as L


def build(work_dir, source="api", background="any_oncology", write=True):
    work = Path(work_dir)
    trials = data.load_trials(work, source=source)
    co, funnel = L.cohort(trials, return_funnel=True)
    lab = L.progression_labels(trials, cohort_df=co, background=background)

    heur = L.heuristic_labels(trials)
    lab = lab.merge(heur.rename(columns={"label": "heuristic_label", "label_reason": "heuristic_reason"}),
                    on="nctid", how="left")
    rep = L.label_report(trials, lab, heuristic=heur)

    other = "condition" if background == "any_oncology" else "any_oncology"
    alt = L.progression_labels(trials, cohort_df=co, background=other)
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

    if write:
        out = work / "cohort_labels.parquet"
        try:
            lab.to_parquet(out, index=False)
        except ImportError:                      # no pyarrow: fall back to CSV
            out = out.with_suffix(".csv"); lab.to_csv(out, index=False)
        rdir = work / "label_report"; rdir.mkdir(exist_ok=True)
        funnel.to_csv(rdir / "funnel.csv", index=False)
        rep["reasons"].to_csv(rdir / "reasons.csv")
        rep["by_start_year"].to_csv(rdir / "by_start_year.csv")
        rep["by_status"].to_csv(rdir / "by_status.csv")
        rep["years_to_phase3"].to_csv(rdir / "years_to_phase3.csv")
        rep["vs_heuristic"].to_csv(rdir / "vs_heuristic.csv")
        bg_cmp.to_csv(rdir / "background_comparison.csv", index=False)
        rep["spot_check"].to_csv(rdir / "spot_check.csv", index=False)
        json.dump({"n_cohort": int(len(co)), "n_labeled": rep["n_labeled"], "base_rate": rep["base_rate"],
                   "background_rule": background}, open(rdir / "summary.json", "w"), indent=2)
        print(f"\nwrote {out} and {rdir}/")
    return lab, rep, funnel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--source", default="api", choices=["api", "synthetic", "zip", "folder"])
    ap.add_argument("--background", default="any_oncology", choices=["any_oncology", "condition"])
    a = ap.parse_args()
    build(a.work_dir, source=a.source, background=a.background)
