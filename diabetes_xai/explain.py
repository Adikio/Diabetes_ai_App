"""SHAP and LIME explanations, case selection, SHAP-vs-LIME comparison and LIME stability tests."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline

from .data import FEATURES
from .evaluation import outcome_labels
from .models import LR_NAME, Experiment

CLASS_NAMES = ["Non-diabetic", "Diabetic"]


@dataclass
class Bundle:
    name: str
    imputer: object      # fitted on training data only
    post: Pipeline       # everything after imputation (scaler + clf, or clf); input = imputed raw units
    clf: object
    scaler: object | None


def make_bundle(exp: Experiment, name: str) -> Bundle:
    best = exp.searches[name].best_estimator_
    post = Pipeline(best.steps[1:])
    scaler = best.named_steps.get("scaler")
    return Bundle(name=name, imputer=best.named_steps["imputer"], post=post, clf=best.named_steps["clf"], scaler=scaler)


def impute(bundle: Bundle, Xn: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(bundle.imputer.transform(Xn), columns=FEATURES, index=Xn.index)


# --------------------------------------------------------------------------- SHAP
def compute_shap(bundle: Bundle, X_background: pd.DataFrame, X_explain: pd.DataFrame):
    """Return (values[n, f] for the 'diabetic' class, base_value, units_label)."""
    if bundle.name == LR_NAME:
        Xb = bundle.scaler.transform(X_background.values)
        Xe = bundle.scaler.transform(X_explain.values)
        expl = shap.LinearExplainer(bundle.clf, shap.maskers.Independent(Xb, max_samples=len(Xb)))
        sv = np.asarray(expl.shap_values(Xe))
        base = np.atleast_1d(expl.expected_value)
        units = "log-odds of diabetes"
    else:
        expl = shap.TreeExplainer(bundle.clf)
        sv = expl.shap_values(X_explain.values, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        base = np.atleast_1d(expl.expected_value)
        units = "probability of diabetes"
    b = float(base[1] if len(base) > 1 else base[0])
    return sv, b, units


def shap_additivity_error(bundle: Bundle, X_explain: pd.DataFrame, sv: np.ndarray, base: float) -> float:
    if bundle.name == LR_NAME:
        target = bundle.post.decision_function(X_explain.values)
    else:
        target = bundle.post.predict_proba(X_explain.values)[:, 1]
    return float(np.max(np.abs(base + sv.sum(axis=1) - target)))


# --------------------------------------------------------------------------- case selection
def pick_cases(y, proba, thr: float) -> dict[str, list[int]]:
    """Positional indices per outcome category, most 'characteristic' first.

    TP / FP: highest predicted probability first (most confident); TN / FN: lowest first.
    """
    y = np.asarray(y)
    proba = np.asarray(proba)
    lab = outcome_labels(y, proba, thr)
    out = {}
    for cat in ["TP", "TN", "FP", "FN"]:
        idx = np.where(lab == cat)[0]
        order = np.argsort(-proba[idx]) if cat in ("TP", "FP") else np.argsort(proba[idx])
        out[cat] = [int(i) for i in idx[order]]
    return out


# --------------------------------------------------------------------------- LIME
def lime_weights(bundle: Bundle, X_train_imp: pd.DataFrame, x_row: np.ndarray, seed: int, num_samples: int = 5000):
    """LIME weights (towards 'diabetic', probability scale) in the same raw units SHAP uses."""
    explainer = LimeTabularExplainer(
        X_train_imp.values,
        feature_names=FEATURES,
        class_names=CLASS_NAMES,
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    exp = explainer.explain_instance(
        np.asarray(x_row, dtype=float),
        bundle.post.predict_proba,
        num_features=len(FEATURES),
        labels=(1,),
        num_samples=num_samples,
    )
    w = np.zeros(len(FEATURES))
    for idx, val in exp.as_map()[1]:
        w[idx] = val
    return w, float(exp.score)


def lime_matrix(bundle, X_train_imp, X_imp_rows: np.ndarray, seed: int, num_samples: int):
    W, R2 = [], []
    for i, row in enumerate(X_imp_rows):
        w, r2 = lime_weights(bundle, X_train_imp, row, seed + i, num_samples)
        W.append(w)
        R2.append(r2)
    return np.array(W), np.array(R2)


def lime_stability(bundle, X_train_imp, x_row, seeds: list[int], num_samples: int, k: int = 3):
    """Repeat LIME with different random seeds on one record and quantify the spread."""
    W = np.array([lime_weights(bundle, X_train_imp, x_row, s, num_samples)[0] for s in seeds])
    tops = [set(np.argsort(-np.abs(w))[:k]) for w in W]
    jac = [len(a & b) / len(a | b) for a, b in combinations(tops, 2)]
    rho = []
    for a, b in combinations(range(len(W)), 2):
        r = spearmanr(np.abs(W[a]), np.abs(W[b])).correlation
        if not np.isnan(r):
            rho.append(r)
    top1 = [int(np.argmax(np.abs(w))) for w in W]
    modal_top1 = max(set(top1), key=top1.count)
    per_feat = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Mean weight": W.mean(axis=0),
            "SD": W.std(axis=0, ddof=1) if len(W) > 1 else 0.0,
            "Min": W.min(axis=0),
            "Max": W.max(axis=0),
            "Sign consistency": [max((np.sign(W[:, j]) > 0).mean(), (np.sign(W[:, j]) < 0).mean()) for j in range(W.shape[1])],
            "Selected in top-k (% runs)": [100 * np.mean([j in t for t in tops]) for j in range(W.shape[1])],
        }
    )
    summary = {
        "runs": len(seeds),
        f"mean_pairwise_top{k}_jaccard": float(np.mean(jac)) if jac else np.nan,
        "mean_pairwise_rank_spearman": float(np.mean(rho)) if rho else np.nan,
        "top1_agreement": float(top1.count(modal_top1) / len(top1)),
        "top1_feature": FEATURES[modal_top1],
        "mean_sign_consistency": float(per_feat["Sign consistency"].mean()),
    }
    return W, per_feat, summary


# --------------------------------------------------------------------------- SHAP vs LIME
def compare_vectors(shap_vec: np.ndarray, lime_vec: np.ndarray, k: int = 3) -> dict:
    top_s = list(np.argsort(-np.abs(shap_vec))[:k])
    top_l = list(np.argsort(-np.abs(lime_vec))[:k])
    jac = len(set(top_s) & set(top_l)) / len(set(top_s) | set(top_l))
    both = (np.abs(shap_vec) > 1e-12) & (np.abs(lime_vec) > 1e-12)
    sign_agree = float(np.mean(np.sign(shap_vec[both]) == np.sign(lime_vec[both]))) if both.any() else np.nan
    union = sorted(set(top_s) | set(top_l))
    sign_agree_top = float(np.mean(np.sign(shap_vec[union]) == np.sign(lime_vec[union]))) if union else np.nan
    rho = spearmanr(np.abs(shap_vec), np.abs(lime_vec)).correlation
    return {
        "SHAP top-k": ", ".join(FEATURES[i] for i in top_s),
        "LIME top-k": ", ".join(FEATURES[i] for i in top_l),
        "Same #1 feature": "Yes" if top_s[0] == top_l[0] else "No",
        "Top-k overlap (Jaccard)": round(jac, 2),
        "Sign agreement (all features)": round(sign_agree, 2) if not np.isnan(sign_agree) else np.nan,
        "Sign agreement (top-k union)": round(sign_agree_top, 2) if not np.isnan(sign_agree_top) else np.nan,
        "Rank correlation (|SHAP| vs |LIME|)": round(float(rho), 2) if not np.isnan(rho) else np.nan,
    }


def global_rank_table(shap_vals: np.ndarray, lime_W: np.ndarray) -> pd.DataFrame:
    s = np.abs(shap_vals).mean(axis=0)
    l = np.abs(lime_W).mean(axis=0)
    df = pd.DataFrame({"Feature": FEATURES, "Mean |SHAP|": s, "Mean |LIME|": l})
    df["SHAP rank"] = df["Mean |SHAP|"].rank(ascending=False, method="min").astype(int)
    df["LIME rank"] = df["Mean |LIME|"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("SHAP rank").reset_index(drop=True)
