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
        preds, cv_acc, best_params, fitted = models.run_models(S, specs, ensembles=False)
        comp = evaluate.evaluate(S["yte"], preds, cv_acc)
        assert set(comp.model) == {"majority_baseline", "logreg", "tree"}
        assert len(evaluate.accuracy_by_phase(df, S, preds)) > 0


if __name__ == "__main__":
    test_json2record_new_fields()
    test_pipeline_runs()
    print("smoke test passed")
