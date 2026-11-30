"""
Models: tune with K-fold CV, retrain on the full training set, predict test.
Moved from Daniel's notebook, section 7 (unchanged; PR 2 adds probabilities and new scoring).

Only scale-sensitive models (logreg, MLP, SVC) get scaled inputs; trees don't need scaling.
"""
import numpy as np
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def model_specs(use_svc=False):
    specs = {   # name: (estimator, param grid, needs scaling?)
        "logreg": (LogisticRegression(max_iter=5000), {"C": [0.01, 0.1, 1, 10]}, True),
        "tree": (DecisionTreeClassifier(random_state=0),
                 {"max_depth": [2, 3, 5, 8, None], "min_samples_leaf": [1, 5, 20]}, False),
        "random_forest": (RandomForestClassifier(random_state=0, n_jobs=-1),
                          {"min_samples_leaf": [1, 5], "max_features": [0.1, 0.5], "max_samples": [0.5, None]}, False),
        "adaboost": (AdaBoostClassifier(random_state=0), {"n_estimators": [25, 50, 100, 200]}, False),
        "grad_boost": (GradientBoostingClassifier(random_state=0),
                       {"learning_rate": [0.05, 0.1], "max_depth": [2, 3], "subsample": [0.8, 1.0]}, False),
        "mlp": (MLPClassifier(max_iter=500, early_stopping=True, random_state=0),
                {"hidden_layer_sizes": [(50,), (100, 50)], "alpha": [0.001, 0.1]}, True),
    }
    if use_svc:
        specs["svc"] = (SVC(probability=True, random_state=0), {"kernel": ["rbf", "poly"], "C": [0.1, 1, 10]}, True)
    return specs


def run_models(S, specs, ensembles=True, cv_folds=3):
    """Grid-search each spec on train, refit on all of train, predict test.

    Returns preds (name -> 0/1 test predictions, incl. a majority baseline), cv_acc, best_params, fitted.
    """
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=0)
    preds, cv_acc, best_params, fitted = {}, {}, {}, {}
    preds["majority_baseline"] = np.full(len(S["yte"]), int(S["ytr"].mean() >= 0.5))
    for name, (est, grid, scale) in specs.items():
        Xa, Xb = (S["Xtr_s"], S["Xte_s"]) if scale else (S["Xtr"].values, S["Xte"].values)
        gs = GridSearchCV(est, grid, cv=kf, scoring="accuracy", n_jobs=-1).fit(Xa, S["ytr"])
        model = est.set_params(**gs.best_params_).fit(Xa, S["ytr"])       # retrain on FULL train
        preds[name], cv_acc[name], best_params[name], fitted[name] = model.predict(Xb), gs.best_score_, gs.best_params_, model
        print(f"{name:14s} best {gs.best_params_}  CV acc {gs.best_score_:.3f}")
    if ensembles:
        members = [(n, fitted[n]) for n in ["random_forest", "grad_boost", "logreg"] if n in fitted]
        for name, ens in [("soft_vote", VotingClassifier(members, voting="soft")),
                          ("stacking", StackingClassifier(members, final_estimator=LogisticRegression(), cv=cv_folds))]:
            preds[name] = ens.fit(S["Xtr_s"], S["ytr"]).predict(S["Xte_s"])
    return preds, cv_acc, best_params, fitted
