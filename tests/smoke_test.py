"""Fast end-to-end check on synthetic data (no download needed).

Run from the repo root:  python tests/smoke_test.py
Takes well under a minute. The numbers are meaningless; it only checks that the pipeline runs.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")

from trialpos import data, evaluate, labels, models, split


def test_json2record_new_fields():
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT00000001", "briefTitle": "t"},
            "statusModule": {"overallStatus": "COMPLETED",
                             "startDateStruct": {"date": "2010-01"},
                             "primaryCompletionDateStruct": {"date": "2012-06"},
                             "completionDateStruct": {"date": "2013-01"}},
            "designModule": {"studyType": "INTERVENTIONAL", "phases": ["PHASE2"]},
            "armsInterventionsModule": {"interventions": [{"type": "DRUG", "name": "Pembrolizumab"}]},
            "conditionsModule": {"conditions": ["Melanoma"]},
        },
        "derivedSection": {
            "conditionBrowseModule": {"meshes": [{"term": "Melanoma"}],
                                      "ancestors": [{"term": "Neoplasms"}, {"term": "Neoplasms, Germ Cell and Embryonal"}]},
            "interventionBrowseModule": {"meshes": [{"term": "pembrolizumab"}],
                                         "ancestors": [{"term": "Antibodies, Monoclonal"}]},
        },
    }
    r = data.json2record(study)
    assert r["phase"] == "Phase 2" and r["overall_status"] == "Completed"
    assert "Neoplasms" in r["condition_ancestors"]
    assert r["intervention_mesh_terms"] == ["pembrolizumab"]
    assert str(r["primary_completion_date"].date()) == "2012-06-01"
    assert data._keep(r) is not None


def test_pipeline_runs():
    with tempfile.TemporaryDirectory() as tmp:
        trials = data.load_trials(tmp, source="synthetic", n_synthetic=600)
        assert {"condition_ancestors", "primary_completion_date"} <= set(trials.columns)
        lab = labels.heuristic_labels(trials)
        df = labels.attach_labels(trials, lab)
        S = split.make_split(df, split="temporal", test_start_year=2015)
        specs = {k: v for k, v in models.model_specs().items() if k in ("logreg", "tree")}
        preds, cv_score, best_params, fitted, probs = models.run_models(S, specs, ensembles=False)
        comp = evaluate.evaluate(S["yte"], preds, {})
        assert set(comp.model) == {"majority_baseline", "logreg", "tree"} and "cv_acc" not in comp.columns
        assert len(evaluate.accuracy_by_phase(df, S, preds)) > 0
        # probabilities, metrics, baselines, calibration
        assert all(((p >= 0) & (p <= 1)).all() for p in probs.values())
        probs["phase_baseline"] = evaluate.phase_baseline_probs(df, S)
        tab = evaluate.prob_metrics(S["yte"], probs, cv_score)
        assert {"pr_auc", "roc_auc", "brier"} <= set(tab.columns)
        assert abs(tab.set_index("model").loc["base_rate", "roc_auc"] - 0.5) < 1e-9
        _, cal = models.calibrate(S, specs, best_params, "logreg", method="sigmoid", cv_folds=3)
        assert len(cal) == len(S["yte"])
        for f in (evaluate.plot_pr_curves, evaluate.plot_roc_curves, evaluate.plot_calibration):
            f(S["yte"], probs)
        assert len(evaluate.leakage_audit(df, S)) > 0
        # history features join as log1p columns
        import numpy as np, pandas as pd
        hist = pd.DataFrame({"nctid": df.nctid, "sponsor_prior_trials": np.arange(len(df))})
        S2 = split.make_split(df, split="temporal", test_start_year=2015, history=hist, drop_features=["start_year"])
        assert "log1p_sponsor_prior_trials" in S2["Xtr"].columns and "start_year" not in S2["Xtr"].columns
        evaluate.save_results(Path(tmp) / "run", df, S, preds, comp, probs=probs, prob_table=tab)
        import json
        metrics = json.loads((Path(tmp) / "run" / "metrics.json").read_text())   # strict JSON: NaN written as null
        assert metrics["base_rate"]["cv_score"] is None
        dep, _ = evaluate.depth_curve(S, depths=(1, 3, None))
        assert {"train_pr_auc", "test_pr_auc", "train_acc"} <= set(dep.columns)
        # SHAP (or permutation fallback), error analysis, figure saving
        fitted_lr = {"logreg": fitted["logreg"]}
        shap_tab, fig, method = evaluate.shap_summary(fitted_lr, S, "logreg", scale=True)
        assert len(shap_tab) == S["Xte"].shape[1] and method in ("shap", "permutation")
        errs = evaluate.error_analysis(df, S, probs, "logreg", n=6)
        assert len(errs) == 6 and "verdict" in errs.columns
        assert errs.kind.str.startswith("missed").sum() == 3 and errs.kind.str.startswith("false").sum() == 3
        lowest_pos = np.sort(np.round(probs["logreg"][S["yte"] == 1], 3))[:3]
        assert np.allclose(np.sort(errs[errs.label == 1].prob.values), lowest_pos)
        evaluate.save_figures(Path(tmp) / "run", {"shap": fig})
        assert (Path(tmp) / "run" / "figures" / "shap.png").exists()


if __name__ == "__main__":
    test_json2record_new_fields()
    test_pipeline_runs()
    print("smoke test passed")
