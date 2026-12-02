"""
Evaluation and plots. Started from Daniel's notebook, sections 5 and 8.

Added for the final runs: probability metrics: PR-AUC (average precision, the headline metric because successes are rare),
ROC-AUC, Brier score, calibration curves, and baselines (training base rate; phase majority for all-phase runs).
The accuracy-style table from Daniel's notebook (evaluate()) is kept for comparison.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.tree import DecisionTreeClassifier

PHASE_ORDER = ["Phase 1", "Phase 1/Phase 2", "Phase 2", "Phase 2/Phase 3", "Phase 3"]


def evaluate(yte, preds, cv_acc=None):
    """Accuracy-style table at a 0.5 cutoff. cv_acc (name -> CV accuracy) only when tuning was on accuracy."""
    rows = []
    for m, p in preds.items():
        rows.append({"model": m, **({"cv_acc": cv_acc.get(m, np.nan)} if cv_acc else {}),
                     "test_acc": accuracy_score(yte, p),
                     "recall_success": recall_score(yte, p, pos_label=1, zero_division=0),
                     "recall_failure": recall_score(yte, p, pos_label=0, zero_division=0),
                     "precision_success": precision_score(yte, p, pos_label=1, zero_division=0)})
    return pd.DataFrame(rows).round(3)


def prob_metrics(yte, probs, cv_score=None):
    """PR-AUC, ROC-AUC and Brier score for each model's test probabilities.

    pr_auc_lift = PR-AUC / test base rate (a model with no signal scores about 1.0).
    A constant prediction has ROC-AUC 0.5 and PR-AUC equal to the positive rate.
    """
    yte = np.asarray(yte)
    rate = yte.mean()
    rows = []
    for m, p in probs.items():
        p = np.asarray(p, dtype=float)
        const = np.ptp(p) == 0
        pr = rate if const else average_precision_score(yte, p)
        rows.append({"model": m, "cv_score": (cv_score or {}).get(m, np.nan), "pr_auc": pr,
                     "pr_auc_lift": pr / rate if rate > 0 else np.nan,
                     "roc_auc": 0.5 if const else roc_auc_score(yte, p),
                     "brier": brier_score_loss(yte, p), "mean_pred": p.mean(), "test_rate": rate})
    return pd.DataFrame(rows).round(3)


def phase_baseline_probs(df, S):
    """Phase-only baseline: each test trial gets its phase's success rate in TRAIN (all-phase runs)."""
    ph = df.phase.values
    rates = pd.Series(S["ytr"]).groupby(ph[S["tr_idx"]]).mean()
    return pd.Series(ph[S["te_idx"]]).map(rates).fillna(S["ytr"].mean()).values


def plot_pr_curves(yte, probs, ax=None):
    """Precision-recall curves; the dotted line is the base rate (what a no-signal model gets)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    for m, p in probs.items():
        if np.ptp(p) == 0:
            continue
        prec, rec, _ = precision_recall_curve(yte, p)
        ax.plot(rec, prec, label=f"{m} (AP {average_precision_score(yte, p):.3f})")
    ax.axhline(np.mean(yte), color="k", ls=":", label=f"base rate {np.mean(yte):.3f}")
    ax.set(xlabel="recall (share of real successes found)", ylabel="precision (share of flagged that succeed)",
           xlim=(0, 1), ylim=(0, 1), title="Precision-recall curves (test)")
    ax.legend(fontsize=8, frameon=False)
    ax.figure.tight_layout()
    return ax.figure


def plot_roc_curves(yte, probs, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    for m, p in probs.items():
        if np.ptp(p) == 0:
            continue
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, label=f"{m} (AUC {roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "k:", label="chance")
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curves (test)")
    ax.legend(fontsize=8, frameon=False)
    ax.figure.tight_layout()
    return ax.figure


def plot_calibration(yte, probs, n_bins=10, strategy="quantile", ax=None):
    """Reliability diagram: predicted probability vs. observed success rate per bin.

    Points on the diagonal = well calibrated. Quantile bins keep enough trials per bin when successes are rare.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    hi = 0
    for m, p in probs.items():
        if np.ptp(p) == 0:
            continue
        frac, mean_pred = calibration_curve(yte, p, n_bins=n_bins, strategy=strategy)
        ax.plot(mean_pred, frac, "o-", ms=4, label=f"{m} (Brier {brier_score_loss(yte, p):.3f})")
        hi = max(hi, mean_pred.max(), frac.max())
    lim = min(1, hi * 1.1 + 0.02)
    ax.plot([0, lim], [0, lim], "k:", label="perfect calibration")
    ax.set(xlabel="predicted probability of success", ylabel="observed success rate",
           xlim=(0, lim), ylim=(0, lim), title="Calibration (test)")
    ax.legend(fontsize=8, frameon=False)
    ax.figure.tight_layout()
    return ax.figure


AUDIT_COLUMNS = ["log_n_locations", "n_countries", "number_of_arms", "n_primary_outcomes", "n_secondary_outcomes"]


def leakage_audit(df, S, cols=AUDIT_COLUMNS):
    """Do registry fields that can be edited after a trial ends mostly reflect HOW it ended?

    The API returns each trial's current record, so e.g. sites can be removed after early termination.
    For each column: mean in completed vs. stopped (terminated/withdrawn/suspended) training trials, the
    standardized mean difference (|smd| > ~0.5 is a red flag), and the mean among label=1 vs label=0.
    """
    X = S["Xtr"]
    status = df["overall_status"].values[S["tr_idx"]]
    done = status == "Completed"
    rows = []
    for c in cols:
        if c not in X.columns:
            continue
        v = X[c].astype(float).values
        a, b = v[done], v[~done]
        sd = np.sqrt((np.nanvar(a) + np.nanvar(b)) / 2) or np.nan
        rows.append({"feature": c, "mean_completed": np.nanmean(a), "mean_stopped": np.nanmean(b),
                     "smd_completed_vs_stopped": (np.nanmean(a) - np.nanmean(b)) / sd,
                     "mean_label1": np.nanmean(v[S["ytr"] == 1]), "mean_label0": np.nanmean(v[S["ytr"] == 0])})
    out = pd.DataFrame(rows).round(3)
    print(f"train: {done.sum()} completed, {(~done).sum()} stopped")
    return out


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
    """Decision tree depth vs overfitting, scored on PR-AUC (accuracy kept in the table for reference).

    Accuracy is misleading here: shallow trees predict "won't advance" for everyone and score the majority rate.
    PR-AUC shows the real pattern: train keeps rising with depth while test peaks and then falls.
    """
    dep = []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d, random_state=0).fit(S["Xtr"].values, S["ytr"])
        p_tr, p_te = t.predict_proba(S["Xtr"].values)[:, 1], t.predict_proba(S["Xte"].values)[:, 1]
        dep.append({"max_depth": str(d),
                    "train_pr_auc": average_precision_score(S["ytr"], p_tr),
                    "test_pr_auc": average_precision_score(S["yte"], p_te),
                    "train_acc": t.score(S["Xtr"].values, S["ytr"]),
                    "test_acc": t.score(S["Xte"].values, S["yte"]), "n_leaves": t.get_n_leaves()})
    dep = pd.DataFrame(dep).round(3)
    fig = plt.figure(figsize=(5, 3.5))
    plt.plot(dep.max_depth, dep.train_pr_auc, "o-", label="train")
    plt.plot(dep.max_depth, dep.test_pr_auc, "o-", label="test")
    plt.axhline(np.mean(S["yte"]), color="k", ls=":", label="test base rate")
    plt.xlabel("max_depth"); plt.ylabel("PR-AUC"); plt.title("Tree depth vs overfitting"); plt.legend()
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


def _write_json(obj, path):
    """json.dump with NaN written as null (bare NaN is not valid JSON) and the file closed properly."""
    import json
    import math
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if math.isnan(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    with open(path, "w") as f:
        json.dump(clean(obj), f, indent=2)


def save_results(run_dir, df, S, preds, comp, by_phase=None, dep=None, imp=None, best_params=None,
                 probs=None, prob_table=None):
    """Write the comparison tables, per-phase accuracy, depth curve, importances, params and test predictions.

    probs / prob_table: test probabilities per model and the prob_metrics() table (also as metrics.json).
    """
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
        _write_json({k: {p: str(v) for p, v in d.items()} for k, d in best_params.items()}, run / "best_params.json")
    if prob_table is not None:
        prob_table.to_csv(run / "prob_metrics.csv", index=False)
        _write_json(prob_table.set_index("model").to_dict(orient="index"), run / "metrics.json")
    ph = df.phase.values[S["te_idx"]]
    pd.DataFrame({"nctid": df.nctid.values[S["te_idx"]], "phase": ph, "label": S["yte"],
                  **{f"pred_{k}": v for k, v in preds.items()},
                  **{f"prob_{k}": np.round(v, 4) for k, v in (probs or {}).items()}}
                 ).to_csv(run / "test_predictions.csv", index=False)
    print("saved to", run.resolve())
    return run


# ---------------------------------------------------------------- interpretation and the results freeze
def shap_summary(fitted, S, name, scale, top=15, max_rows=2000, seed=0):
    """SHAP summary for one fitted model on the TEST set: which features push P(success) up or down.

    Uses TreeExplainer for tree models and LinearExplainer for logistic regression. Falls back to
    sklearn permutation_importance (scored on average precision) if the shap package isn't installed.
    Returns (table of mean |SHAP| or permutation importance per feature, figure, method used).
    """
    model = fitted[name]
    X = pd.DataFrame(S["Xte_s"] if scale else S["Xte"].values, columns=S["Xte"].columns)
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    try:
        import shap
        if hasattr(model, "estimators_") or hasattr(model, "tree_"):
            sv = shap.TreeExplainer(model).shap_values(X)
        else:
            background = pd.DataFrame(S["Xtr_s"] if scale else S["Xtr"].values, columns=S["Xtr"].columns)
            sv = shap.LinearExplainer(model, background).shap_values(X)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        if sv.ndim == 3:                       # (rows, features, classes) -> class 1 = success
            sv = sv[:, :, 1]
        plt.figure()
        shap.summary_plot(sv, X, max_display=top, show=False)
        fig = plt.gcf()
        fig.suptitle(f"SHAP summary: {name} (test set)", y=1.0)
        fig.tight_layout()
        table = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
        return table.round(4).to_frame("mean_abs_shap"), fig, "shap"
    except ImportError:
        from sklearn.inspection import permutation_importance
        Xb = S["Xte_s"] if scale else S["Xte"].values
        r = permutation_importance(model, Xb, S["yte"], scoring="average_precision", n_repeats=10, random_state=seed)
        table = pd.Series(r.importances_mean, index=S["Xte"].columns).sort_values(ascending=False)
        ax = table.head(top)[::-1].plot.barh(figsize=(6, 5),
                                            title=f"Permutation importance: {name} (drop in test PR-AUC)")
        ax.figure.tight_layout()
        return table.round(4).to_frame("perm_importance"), ax.figure, "permutation"


def error_analysis(df, S, probs, name, n=20):
    """The most confident wrong predictions on the test set, for checking whether the model or the label was wrong.

    Takes n // 2 of each kind, so both show up even though no prediction gets near 1:
      missed success: lowest P(success) among trials that advanced
      false alarm:    highest P(success) among trials that did not advance
    Adds the label details (matched Phase 3 trial, drugs) and an empty `verdict` column to fill in by hand
    (model error / label error / unsure).
    """
    te = df.iloc[S["te_idx"]].copy()
    te["prob"] = probs[name]
    te["kind"] = np.where(te["label"] == 1, "missed success (low prob, advanced)", "false alarm (high prob, did not advance)")
    k = n // 2
    out = pd.concat([te[te.label == 1].nsmallest(k, "prob"), te[te.label == 0].nlargest(n - k, "prob")])
    cols = ["nctid", "kind", "prob", "label", "label_reason", "matched_phase3_nct", "years_to_phase3",
            "new_drugs", "brief_title", "lead_sponsor", "phase", "start_date", "overall_status"]
    out = out[[c for c in cols if c in out.columns]].copy()
    out["prob"] = out["prob"].round(3)
    out["verdict"] = ""
    return out.reset_index(drop=True)


def save_figures(run_dir, figs, dpi=150):
    """Save each figure in figs (name -> matplotlib figure) as run_dir/figures/<name>.png."""
    from pathlib import Path
    out = Path(run_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figs.items():
        if fig is not None:
            fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")
    print(f"saved {len(figs)} figures to {out}")
    return out
