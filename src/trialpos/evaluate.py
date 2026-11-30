"""
Evaluation and plots. Moved from Daniel's notebook, sections 5 and 8 (unchanged).
PR 2 adds probability metrics (PR-AUC, ROC-AUC, Brier, calibration) here.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

PHASE_ORDER = ["Phase 1", "Phase 1/Phase 2", "Phase 2", "Phase 2/Phase 3", "Phase 3"]


def evaluate(yte, preds, cv_acc):
    rows = []
    for m, p in preds.items():
        rows.append({"model": m, "cv_acc": cv_acc.get(m, np.nan), "test_acc": accuracy_score(yte, p),
                     "recall_success": recall_score(yte, p, pos_label=1, zero_division=0),
                     "recall_failure": recall_score(yte, p, pos_label=0, zero_division=0),
                     "precision_success": precision_score(yte, p, pos_label=1, zero_division=0)})
    return pd.DataFrame(rows).round(3)


def success_by_phase(df):
    rates = df.groupby("phase").label.agg(n="count", success_rate="mean")
    return rates.loc[[p for p in PHASE_ORDER if p in rates.index]]


def plot_success_by_phase(df):
    rates = success_by_phase(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(rates.index, rates.success_rate, color="#1B2A47")
    ax.axhline(df.label.mean(), color="#E08A3C", ls="--", label=f"overall {df.label.mean():.0%}")
    for b, (rate, n) in zip(bars, zip(rates.success_rate, rates.n)):
        ax.text(b.get_x() + b.get_width() / 2, rate + 0.02, f"{rate:.0%}\n(n={n:,})", ha="center", fontsize=9)
    ax.set(ylim=(0, 1.1), ylabel="share of trials labeled success", title="Success rate by phase")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    plt.xticks(rotation=15); fig.tight_layout()
    return fig


def plot_test_accuracy(comp):
    base = comp.loc[comp.model == "majority_baseline", "test_acc"].item()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(comp.model, comp.test_acc); ax.axvline(base, color="k", ls=":", label="majority baseline")
    ax.set(xlabel="test accuracy", xlim=(0, 1)); ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_confusion_matrices(yte, preds):
    """Rows = true, columns = predicted."""
    names = list(preds)
    ncol = (len(names) + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(3.2 * ncol, 6.4))
    for ax, m in zip(axes.ravel(), names):
        cm = confusion_matrix(yte, preds[m], labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set(title=m, xticks=[0, 1], yticks=[0, 1], xticklabels=["fail", "success"],
               yticklabels=["fail", "success"], xlabel="predicted", ylabel="true")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def accuracy_by_phase(df, S, preds):
    ph = df.phase.values[S["te_idx"]]
    by_phase = pd.DataFrame({m: pd.Series(p == S["yte"]).groupby(ph).mean() for m, p in preds.items()})
    by_phase.insert(0, "n_test", pd.Series(ph).value_counts())
    return by_phase.round(3)


def depth_curve(S, depths=(1, 2, 3, 5, 8, 12, None)):
    """Decision tree depth vs overfitting: train accuracy keeps rising, test accuracy doesn't."""
    dep = []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(S["Xtr"].values, S["ytr"])
        dep.append({"max_depth": str(d), "train_acc": t.score(S["Xtr"].values, S["ytr"]),
                    "test_acc": t.score(S["Xte"].values, S["yte"]), "n_leaves": t.get_n_leaves()})
    dep = pd.DataFrame(dep).round(3)
    fig = plt.figure(figsize=(5, 3.5))
    plt.plot(dep.max_depth, dep.train_acc, "o-", label="train"); plt.plot(dep.max_depth, dep.test_acc, "o-", label="test")
    plt.xlabel("max_depth"); plt.ylabel("accuracy"); plt.title("Tree depth vs overfitting"); plt.legend()
    return dep, fig


def rf_importances(fitted, S, top=15):
    """Random forest impurity-based importances (sorted) and a bar chart of the top ones."""
    imp = pd.Series(fitted["random_forest"].feature_importances_, index=S["Xtr"].columns).sort_values(ascending=False)
    ax = imp.head(top)[::-1].plot.barh(figsize=(6, 5), title=f"Random forest feature importance (top {top})")
    ax.figure.tight_layout()
    return imp, ax.figure


def logreg_coefs(fitted, S, top=15):
    """Logistic regression weights on standardized features (+ pushes toward success)."""
    coef = pd.Series(fitted["logreg"].coef_[0], index=S["Xtr"].columns)
    return coef.reindex(coef.abs().sort_values(ascending=False).index).head(top).round(3).to_frame("logreg_coef")


def save_results(run_dir, df, S, preds, comp, by_phase=None, dep=None, imp=None, best_params=None):
    """Write the comparison table, per-phase accuracy, depth curve, importances, params and test predictions."""
    import json
    from pathlib import Path
    run = Path(run_dir); run.mkdir(parents=True, exist_ok=True)
    comp.to_csv(run / "model_comparison.csv", index=False)
    if by_phase is not None:
        by_phase.round(3).to_csv(run / "per_phase_accuracy.csv")
    if dep is not None:
        dep.to_csv(run / "depth_vs_overfitting.csv", index=False)
    if imp is not None:
        imp.round(4).to_csv(run / "rf_feature_importances.csv", header=["importance"])
    if best_params is not None:
        json.dump({k: {p: str(v) for p, v in d.items()} for k, d in best_params.items()},
                  open(run / "best_params.json", "w"), indent=2)
    ph = df.phase.values[S["te_idx"]]
    pd.DataFrame({"nctid": df.nctid.values[S["te_idx"]], "phase": ph, "label": S["yte"],
                  **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(run / "test_predictions.csv", index=False)
    print("saved to", run.resolve())
    return run
