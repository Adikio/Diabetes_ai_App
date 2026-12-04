"""Test-set evaluation, uncertainty, error analysis, threshold analysis and subgroup checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .data import FEATURES
from .models import Experiment


def metrics_at(y, proba, thr: float = 0.5) -> dict:
    y = np.asarray(y)
    proba = np.asarray(proba)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "Accuracy": (tp + tn) / len(y),
        "Precision": prec,
        "Recall (sensitivity)": rec,
        "Specificity": spec,
        "F1-score": f1,
        "ROC-AUC": roc_auc_score(y, proba) if len(np.unique(y)) == 2 else np.nan,
        "PR-AUC": average_precision_score(y, proba) if len(np.unique(y)) == 2 else np.nan,
        "Balanced accuracy": (rec + spec) / 2,
        "MCC": matthews_corrcoef(y, pred) if len(np.unique(pred)) > 1 else 0.0,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def metrics_table(exp: Experiment, thr: float) -> pd.DataFrame:
    rows = {name: metrics_at(exp.y_test, p, thr) for name, p in exp.proba_test.items()}
    return pd.DataFrame(rows).T


def confusion(exp: Experiment, name: str, thr: float) -> np.ndarray:
    pred = (exp.proba_test[name] >= thr).astype(int)
    return confusion_matrix(exp.y_test, pred, labels=[0, 1])


# --------------------------------------------------------------------------- uncertainty
_BOOT_METRICS = ["Accuracy", "Precision", "Recall (sensitivity)", "F1-score", "ROC-AUC"]


def bootstrap_comparison(exp: Experiment, thr: float, n_boot: int = 1000, seed: int = 0):
    """Percentile bootstrap CIs on the test set; identical resamples for both models (paired)."""
    from .models import LR_NAME, RF_NAME

    y = exp.y_test.values
    n = len(y)
    rng = np.random.default_rng(seed)
    store = {m: {k: [] for k in _BOOT_METRICS} for m in (LR_NAME, RF_NAME)}
    diff = {k: [] for k in _BOOT_METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        res = {}
        for m in (LR_NAME, RF_NAME):
            r = metrics_at(yb, exp.proba_test[m][idx], thr)
            res[m] = r
            for k in _BOOT_METRICS:
                store[m][k].append(r[k])
        for k in _BOOT_METRICS:
            diff[k].append(res[RF_NAME][k] - res[LR_NAME][k])
    point = {m: metrics_at(y, exp.proba_test[m], thr) for m in (LR_NAME, RF_NAME)}
    ci_rows = []
    for m in (LR_NAME, RF_NAME):
        for k in _BOOT_METRICS:
            a = np.array(store[m][k])
            ci_rows.append({"Model": m, "Metric": k, "Estimate": point[m][k],
                            "CI 2.5%": np.nanpercentile(a, 2.5), "CI 97.5%": np.nanpercentile(a, 97.5)})
    d_rows = []
    for k in _BOOT_METRICS:
        a = np.array(diff[k])
        lo, hi = np.nanpercentile(a, [2.5, 97.5])
        d_rows.append({"Metric": k, "RF minus LR": point[RF_NAME][k] - point[LR_NAME][k],
                       "CI 2.5%": lo, "CI 97.5%": hi,
                       "CI excludes 0?": "Yes" if (lo > 0 or hi < 0) else "No"})
    return pd.DataFrame(ci_rows), pd.DataFrame(d_rows)


def mcnemar_exact(exp: Experiment, thr: float) -> dict:
    from .models import LR_NAME, RF_NAME

    y = exp.y_test.values
    lr_ok = (exp.proba_test[LR_NAME] >= thr).astype(int) == y
    rf_ok = (exp.proba_test[RF_NAME] >= thr).astype(int) == y
    b = int((lr_ok & ~rf_ok).sum())   # LR right, RF wrong
    c = int((~lr_ok & rf_ok).sum())   # LR wrong, RF right
    p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    return {"both_correct": int((lr_ok & rf_ok).sum()), "both_wrong": int((~lr_ok & ~rf_ok).sum()),
            "only_LR_correct": b, "only_RF_correct": c, "p_value": float(p)}


# --------------------------------------------------------------------------- error analysis
def outcome_labels(y, proba, thr) -> np.ndarray:
    y = np.asarray(y)
    pred = (np.asarray(proba) >= thr).astype(int)
    out = np.empty(len(y), dtype=object)
    out[(y == 1) & (pred == 1)] = "TP"
    out[(y == 0) & (pred == 0)] = "TN"
    out[(y == 0) & (pred == 1)] = "FP"
    out[(y == 1) & (pred == 0)] = "FN"
    return out


def error_profile(exp: Experiment, name: str, thr: float) -> pd.DataFrame:
    lab = outcome_labels(exp.y_test, exp.proba_test[name], thr)
    d = exp.Xn_test.copy()
    d["Result"] = lab
    d["Predicted probability"] = exp.proba_test[name]
    med = d.groupby("Result")[FEATURES + ["Predicted probability"]].median().T
    med = med.reindex(columns=[c for c in ["TP", "TN", "FP", "FN"] if c in med.columns])
    cnt = pd.Series(d["Result"].value_counts(), name="n").reindex(med.columns)
    med.loc["n (records)"] = cnt
    return med


def error_overlap(exp: Experiment, thr: float) -> pd.DataFrame:
    from .models import LR_NAME, RF_NAME

    y = exp.y_test.values
    lr = (exp.proba_test[LR_NAME] >= thr).astype(int)
    rf = (exp.proba_test[RF_NAME] >= thr).astype(int)
    rows = []
    for label, cond in {
        "False negatives": (y == 1),
        "False positives": (y == 0),
    }.items():
        wrong_lr = cond & (lr != y)
        wrong_rf = cond & (rf != y)
        rows.append({"Error type": label, "LR errors": int(wrong_lr.sum()), "RF errors": int(wrong_rf.sum()),
                     "Both models wrong": int((wrong_lr & wrong_rf).sum()),
                     "Only LR wrong": int((wrong_lr & ~wrong_rf).sum()), "Only RF wrong": int((~wrong_lr & wrong_rf).sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- threshold analysis (training OOF only)
def oof_probabilities(exp: Experiment, name: str) -> np.ndarray:
    est = clone(exp.searches[name].best_estimator_)
    cv = StratifiedKFold(n_splits=exp.cv_folds, shuffle=True, random_state=exp.seed)
    return cross_val_predict(est, exp.Xn_train, exp.y_train, cv=cv, method="predict_proba")[:, 1]


def threshold_curve(y, proba, thresholds=None) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        m = metrics_at(y, proba, float(t))
        rows.append({"Threshold": float(t), "Precision": m["Precision"], "Recall": m["Recall (sensitivity)"],
                     "Specificity": m["Specificity"], "F1": m["F1-score"], "FP": m["FP"], "FN": m["FN"]})
    return pd.DataFrame(rows)


def suggest_thresholds(curve: pd.DataFrame, target_recall: float = 0.80) -> dict:
    best_f1 = curve.loc[curve["F1"].idxmax()]
    ok = curve[curve["Recall"] >= target_recall]
    rec = ok.loc[ok["Precision"].idxmax()] if len(ok) else None
    return {"max_f1": float(best_f1["Threshold"]),
            "recall_target": float(rec["Threshold"]) if rec is not None else None}


# --------------------------------------------------------------------------- subgroup checks
def subgroup_table(exp: Experiment, name: str, thr: float) -> pd.DataFrame:
    d = exp.Xn_test.copy()
    d["y"] = exp.y_test.values
    d["p"] = exp.proba_test[name]
    groupers = {
        "Age group": pd.cut(d["Age"], [0, 29, 44, 200], labels=["<30", "30-44", "45+"]),
        "BMI band": pd.cut(d["BMI"], [0, 24.99, 29.99, 200], labels=["<25", "25-29.9", "30+"]).astype(object).where(d["BMI"].notna(), "BMI missing"),
        "Pregnancies": pd.cut(d["Pregnancies"], [-1, 0, 3, 100], labels=["0", "1-3", "4+"]),
    }
    rows = []
    for gname, g in groupers.items():
        for level in pd.unique(g.dropna()):
            sub = d[g == level]
            if len(sub) == 0:
                continue
            m = metrics_at(sub["y"], sub["p"], thr)
            has_both = sub["y"].nunique() == 2
            rows.append({
                "Grouping": gname, "Group": str(level), "n": len(sub),
                "Diabetic rate": round(sub["y"].mean(), 3),
                "Recall": round(m["Recall (sensitivity)"], 3) if sub["y"].sum() else np.nan,
                "False-positive rate": round(1 - m["Specificity"], 3) if (sub["y"] == 0).sum() else np.nan,
                "ROC-AUC": round(m["ROC-AUC"], 3) if has_both else np.nan,
                "Small-sample warning": "n < 30" if len(sub) < 30 else "",
            })
    return pd.DataFrame(rows).sort_values(["Grouping", "Group"]).reset_index(drop=True)
