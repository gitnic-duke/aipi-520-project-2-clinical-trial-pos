"""
Models: tune with stratified K-fold CV, retrain on the full training set, predict test probabilities.
Started from Daniel's notebook, section 7. Changed for the final runs: probabilities everywhere, tuning on average precision
(PR-AUC), and probability calibration on the chosen model.

Only scale-sensitive models (logreg, MLP, SVC) get scaled inputs; trees don't need scaling.
"""
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CORE_MODELS = ["logreg", "random_forest", "grad_boost"]   # the model ladder for the final runs


def model_specs(use_svc=False, names=None):
    """name -> (estimator, param grid, needs scaling?). names: keep only these (e.g. CORE_MODELS)."""
    specs = {
        "logreg": (LogisticRegression(max_iter=5000), {"C": [0.01, 0.1, 1, 10]}, True),
        "tree": (DecisionTreeClassifier(random_state=0),
                 {"max_depth": [2, 3, 5, 8, None], "min_samples_leaf": [1, 5, 20]}, False),
        "random_forest": (RandomForestClassifier(random_state=0),       # GridSearchCV already uses every core
                          {"min_samples_leaf": [1, 5, 20], "max_features": [0.1, 0.3], "max_samples": [0.5, None]}, False),
        "adaboost": (AdaBoostClassifier(random_state=0), {"n_estimators": [25, 50, 100, 200]}, False),
        "grad_boost": (GradientBoostingClassifier(random_state=0),
                       {"learning_rate": [0.05, 0.1], "max_depth": [2, 3], "subsample": [0.8, 1.0]}, False),
        "mlp": (MLPClassifier(max_iter=500, early_stopping=True, random_state=0),
                {"hidden_layer_sizes": [(50,), (100, 50)], "alpha": [0.001, 0.1]}, True),
    }
    if use_svc:
        specs["svc"] = (SVC(probability=True, random_state=0), {"kernel": ["rbf", "poly"], "C": [0.1, 1, 10]}, True)
    if names is not None:
        specs = {k: v for k, v in specs.items() if k in names}
    return specs


def _xy(S, scale):
    return (S["Xtr_s"], S["Xte_s"]) if scale else (S["Xtr"].values, S["Xte"].values)


def run_models(S, specs, ensembles=True, cv_folds=3, scoring="average_precision"):
    """Grid-search each spec on train (stratified K-fold), refit on all of train, score test.

    scoring: "average_precision" (PR-AUC, default: the positive class is rare) or e.g. "accuracy", "roc_auc".
    Returns
      preds        name -> 0/1 test predictions at a 0.5 cutoff (incl. majority baseline)
      cv_score     name -> best mean CV score (in `scoring` units)
      best_params  name -> best grid params
      fitted       name -> model refit on all of train
      probs        name -> predicted P(success) on test (incl. "base_rate": the training success rate for everyone)
    """
    kf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=0)
    preds, cv_score, best_params, fitted, probs = {}, {}, {}, {}, {}
    base = S["ytr"].mean()
    preds["majority_baseline"] = np.full(len(S["yte"]), int(base >= 0.5))
    probs["base_rate"] = np.full(len(S["yte"]), base)
    for name, (est, grid, scale) in specs.items():
        Xa, Xb = _xy(S, scale)
        gs = GridSearchCV(clone(est), grid, cv=kf, scoring=scoring, n_jobs=-1).fit(Xa, S["ytr"])
        model = gs.best_estimator_            # refit=True: GridSearchCV already retrained it on the FULL train set
        probs[name] = model.predict_proba(Xb)[:, 1]
        preds[name] = (probs[name] >= 0.5).astype(int)
        cv_score[name], best_params[name], fitted[name] = gs.best_score_, gs.best_params_, model
        print(f"{name:14s} best {gs.best_params_}  CV {scoring} {gs.best_score_:.3f}")
    if ensembles:
        members = [(n, fitted[n]) for n in ["random_forest", "grad_boost", "logreg"] if n in fitted]
        for name, ens in [("soft_vote", VotingClassifier(members, voting="soft")),
                          ("stacking", StackingClassifier(members, final_estimator=LogisticRegression(), cv=cv_folds))]:
            probs[name] = ens.fit(S["Xtr_s"], S["ytr"]).predict_proba(S["Xte_s"])[:, 1]
            preds[name] = (probs[name] >= 0.5).astype(int)
    return preds, cv_score, best_params, fitted, probs


def calibrate(S, specs, best_params, name, method="isotonic", cv_folds=5):
    """Recalibrate one tuned model with CalibratedClassifierCV, fit on TRAIN only (internal CV), never on test.

    method: "sigmoid" (Platt) or "isotonic". Returns (fitted calibrated model, test probabilities).
    """
    est, _, scale = specs[name]
    Xa, Xb = _xy(S, scale)
    base = clone(est).set_params(**best_params[name])
    cal = CalibratedClassifierCV(base, method=method,
                                 cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=0)).fit(Xa, S["ytr"])
    return cal, cal.predict_proba(Xb)[:, 1]
