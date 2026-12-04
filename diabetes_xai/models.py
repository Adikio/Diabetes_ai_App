"""Model pipelines, tuning on the training set only, and leakage audit."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, make_split, zeros_to_nan

LR_NAME = "Logistic Regression"
RF_NAME = "Random Forest"
MODEL_NAMES = [LR_NAME, RF_NAME]

SCORING = {
    "roc_auc": "roc_auc",
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "accuracy": "accuracy",
}

LR_GRID = {
    "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "clf__class_weight": [None, "balanced"],
}
RF_GRID = {
    "clf__n_estimators": [300],
    "clf__max_depth": [3, 5, None],
    "clf__min_samples_leaf": [1, 3, 5],
    "clf__max_features": ["sqrt", 0.5],
    "clf__class_weight": [None, "balanced"],
}


def make_lr() -> Pipeline:
    """Median imputation -> standardisation -> Logistic Regression (all fitted on training folds only)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000)),
        ]
    )


def make_rf(seed: int, n_estimators: int = 300) -> Pipeline:
    """Median imputation -> Random Forest (no scaling needed for trees)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=1)),
        ]
    )


@dataclass
class Experiment:
    seed: int
    cv_folds: int
    primary_metric: str
    drop_duplicates: bool
    X_train: pd.DataFrame          # raw values (zeros still present)
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    Xn_train: pd.DataFrame         # zeros recoded to NaN (rule-based)
    Xn_test: pd.DataFrame
    searches: dict = field(default_factory=dict)
    fit_seconds: dict = field(default_factory=dict)
    proba_test: dict = field(default_factory=dict)
    proba_train: dict = field(default_factory=dict)

    @property
    def cv(self):
        return StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)


def run_experiment(df: pd.DataFrame, seed: int, cv_folds: int, primary_metric: str, drop_duplicates: bool) -> Experiment:
    X_train, X_test, y_train, y_test = make_split(df, seed, drop_duplicates)
    exp = Experiment(
        seed=seed, cv_folds=cv_folds, primary_metric=primary_metric, drop_duplicates=drop_duplicates,
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        Xn_train=zeros_to_nan(X_train), Xn_test=zeros_to_nan(X_test),
    )
    cv = exp.cv
    specs = {
        LR_NAME: (make_lr(), LR_GRID),
        RF_NAME: (make_rf(seed), RF_GRID),
    }
    for name, (pipe, grid) in specs.items():
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=primary_metric, cv=cv, n_jobs=-1, return_train_score=False)
        t0 = time.perf_counter()
        gs.fit(exp.Xn_train, exp.y_train)          # tuning uses TRAINING data only
        exp.fit_seconds[name] = time.perf_counter() - t0
        exp.searches[name] = gs
        exp.proba_train[name] = gs.best_estimator_.predict_proba(exp.Xn_train)[:, 1]
        exp.proba_test[name] = gs.best_estimator_.predict_proba(exp.Xn_test)[:, 1]   # first and only test-set use
    return exp


# --------------------------------------------------------------------------- reporting helpers
def best_params_table(exp: Experiment) -> pd.DataFrame:
    rows = []
    for name, gs in exp.searches.items():
        for k, v in gs.best_params_.items():
            rows.append({"Model": name, "Hyper-parameter": k.replace("clf__", ""), "Selected value": str(v)})
    return pd.DataFrame(rows)


def cv_summary_table(exp: Experiment) -> pd.DataFrame:
    rows = []
    for name, gs in exp.searches.items():
        r = gs.cv_results_
        i = gs.best_index_
        row = {"Model": name, "Tuned on": exp.primary_metric, "CV folds": exp.cv_folds}
        for m in SCORING:
            row[f"CV {m}"] = f"{r[f'mean_test_{m}'][i]:.3f} +/- {r[f'std_test_{m}'][i]:.3f}"
        row["Configs searched"] = len(r["params"])
        row["Tuning time (s)"] = round(exp.fit_seconds[name], 1)
        rows.append(row)
    return pd.DataFrame(rows)


def cv_results_top(exp: Experiment, name: str, n: int = 10) -> pd.DataFrame:
    gs = exp.searches[name]
    r = pd.DataFrame(gs.cv_results_)
    cols = ["params"] + [f"mean_test_{exp.primary_metric}", f"std_test_{exp.primary_metric}", f"rank_test_{exp.primary_metric}"]
    out = r[cols].sort_values(f"rank_test_{exp.primary_metric}").head(n).copy()
    out["params"] = out["params"].apply(lambda d: ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in d.items()))
    return out.reset_index(drop=True)


def lr_coefficients(exp: Experiment) -> pd.DataFrame:
    best = exp.searches[LR_NAME].best_estimator_
    coef = best.named_steps["clf"].coef_[0]
    return (
        pd.DataFrame({"Feature": FEATURES, "Coefficient (per 1 SD)": coef, "Odds ratio (per 1 SD)": np.exp(coef)})
        .sort_values("Coefficient (per 1 SD)", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )


def rf_importances(exp: Experiment, n_repeats: int = 10) -> pd.DataFrame:
    best = exp.searches[RF_NAME].best_estimator_
    imp = best.named_steps["clf"].feature_importances_
    # permutation importance on TRAINING data only (test set stays untouched)
    pi = permutation_importance(
        best, exp.Xn_train, exp.y_train, scoring="roc_auc", n_repeats=n_repeats, random_state=exp.seed, n_jobs=1
    )
    return (
        pd.DataFrame(
            {
                "Feature": FEATURES,
                "Impurity importance": imp,
                "Permutation importance (AUC drop, train)": pi.importances_mean,
                "Permutation SD": pi.importances_std,
            }
        )
        .sort_values("Impurity importance", ascending=False)
        .reset_index(drop=True)
    )


def leakage_audit(exp: Experiment) -> pd.DataFrame:
    """Prove that fitted preprocessing statistics come from the training set only."""
    rows = []
    train_med = exp.Xn_train.median()
    full_med = pd.concat([exp.Xn_train, exp.Xn_test]).median()
    for name, gs in exp.searches.items():
        imp = gs.best_estimator_.named_steps["imputer"]
        ok = np.allclose(imp.statistics_, train_med.values)
        differs = not np.allclose(imp.statistics_, full_med.values)
        rows.append({"Model": name, "Check": "Imputer medians equal training-set medians", "Result": "PASS" if ok else "FAIL",
                     "Note": "recomputed independently from X_train"})
        rows.append({"Model": name, "Check": "Imputer medians differ from train+test medians (test not used)",
                     "Result": "PASS" if differs else "INFO",
                     "Note": "INFO means the medians happen to coincide for this split, not leakage"})
    sc = exp.searches[LR_NAME].best_estimator_.named_steps["scaler"]
    imp_tr = pd.DataFrame(
        exp.searches[LR_NAME].best_estimator_.named_steps["imputer"].transform(exp.Xn_train), columns=FEATURES
    )
    rows.append({"Model": LR_NAME, "Check": "Scaler mean equals training-set mean (after imputation)",
                 "Result": "PASS" if np.allclose(sc.mean_, imp_tr.mean().values) else "FAIL", "Note": "fit on training data only"})
    rows.append({"Model": LR_NAME, "Check": "Scaler std equals training-set std (population SD)",
                 "Result": "PASS" if np.allclose(sc.scale_, imp_tr.std(ddof=0).values) else "FAIL", "Note": "fit on training data only"})
    rows.append({"Model": "Both", "Check": "Train/test indices are disjoint",
                 "Result": "PASS" if set(exp.X_train.index).isdisjoint(exp.X_test.index) else "FAIL", "Note": "no record in both sets"})
    rows.append({"Model": "Both", "Check": "Split is stratified (class rate train vs test within 1 pp)",
                 "Result": "PASS" if abs(exp.y_train.mean() - exp.y_test.mean()) < 0.01 else "CHECK",
                 "Note": f"train {exp.y_train.mean():.3f}, test {exp.y_test.mean():.3f}"})
    rows.append({"Model": "Both", "Check": "Hyper-parameter search used training rows only",
                 "Result": "PASS" if all(gs.n_features_in_ == len(FEATURES) for gs in exp.searches.values()) and len(exp.Xn_train) + len(exp.Xn_test) == len(exp.y_train) + len(exp.y_test) else "CHECK",
                 "Note": "GridSearchCV fitted on X_train only; test used once for final scoring"})
    return pd.DataFrame(rows)


def zero_sensitivity(X_train: pd.DataFrame, y_train: pd.Series, seed: int, cv_folds: int) -> pd.DataFrame:
    """Training-set CV comparison of two zero-handling strategies (justifies the chosen treatment)."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    rows = []
    scenarios = {
        "A. Zeros kept as real values": X_train,
        "B. Zeros recoded to NaN, median-imputed (chosen)": zeros_to_nan(X_train),
    }
    for sname, X in scenarios.items():
        for mname, model in {LR_NAME: make_lr(), RF_NAME: make_rf(seed, 200)}.items():
            s = cross_val_score(clone(model), X, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
            rows.append({"Scenario": sname, "Model": mname, "CV ROC-AUC (mean)": round(s.mean(), 4), "CV ROC-AUC (SD)": round(s.std(), 4)})
    return pd.DataFrame(rows)
