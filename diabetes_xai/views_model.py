"""Sections 5-6: modelling and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from . import data as D
from . import evaluation as ev
from . import models as M
from . import plots as P
from . import state as S
from .ui import df_show, disclaimer, fig_show, status_table


# =========================================================================== 5. models
def modelling(ctx):
    st.header("5. Classification models and tuning")
    disclaimer()
    exp = ctx.exp()

    st.subheader("Design")
    df_show(
        pd.DataFrame(
            [
                ("Logistic Regression", "Interpretable baseline", "Median imputer -> StandardScaler -> LogisticRegression (L2)", "C in {0.001 ... 100}; class_weight in {None, balanced}"),
                ("Random Forest", "Flexible non-linear model", "Median imputer -> RandomForest (no scaling)", "max_depth in {3, 5, None}; min_samples_leaf in {1, 3, 5}; max_features in {sqrt, 0.5}; class_weight in {None, balanced}; 300 trees"),
            ],
            columns=["Model", "Role", "Pipeline", "Tuning grid"],
        ).set_index("Model")
    )
    st.markdown(
        f"""
- **Split:** 80:20, stratified on `Outcome`, random_state = {ctx.seed}: {len(exp.X_train)} training / {len(exp.X_test)} test records.
- **Tuning:** {ctx.cv}-fold stratified cross-validation, grid search, optimised for **{ctx.primary}**, on the **training set only**. The test set was used once, after tuning, to score the final models.
- **Multi-metric CV:** ROC-AUC, F1, recall, precision and accuracy are all recorded for every configuration.
"""
    )

    st.subheader("Selected hyper-parameters")
    df_show(M.best_params_table(exp).set_index("Model"))
    st.subheader("Cross-validated performance of the selected configuration (training data)")
    df_show(M.cv_summary_table(exp).set_index("Model"))
    which = st.selectbox("Inspect the top configurations for", M.MODEL_NAMES)
    df_show(M.cv_results_top(exp, which, 10))

    st.subheader("Model internals")
    a, b = st.columns(2)
    with a:
        st.markdown("**Logistic Regression coefficients (standardised features)**")
        lr = M.lr_coefficients(exp)
        df_show(lr.round(3).set_index("Feature"))
        st.caption("Odds ratio = factor change in the odds of diabetes for a one-standard-deviation increase, other features held fixed.")
    with b:
        st.markdown("**Random Forest importances**")
        imp = S.get_rf_importance(ctx.exp_key, exp)
        df_show(imp.round(4).set_index("Feature"))
        st.caption("Impurity importance is biased towards continuous / high-cardinality features and is diluted by correlated predictors; permutation importance (training data) is shown alongside.")

    st.subheader("Leakage audit")
    status_table(M.leakage_audit(exp), col="Result")


# =========================================================================== 6. evaluation
def evaluation(ctx):
    st.header("6. Model evaluation (held-out test set)")
    disclaimer()
    exp, thr = ctx.exp(), ctx.thr
    y = exp.y_test

    st.info(f"Decision threshold in use: **{thr:.2f}** (change it in the sidebar; choose it from the training-set analysis below, never from the test set).")
    st.subheader("Metrics: both models on the same test records")
    mt = ev.metrics_table(exp, thr)
    show = mt[["Accuracy", "Precision", "Recall (sensitivity)", "Specificity", "F1-score", "ROC-AUC", "PR-AUC", "Balanced accuracy", "MCC"]].round(3)
    df_show(show)
    st.caption("Accuracy is reported but never used alone. In screening, a false negative (missed diabetic) is usually costlier than a false positive, so recall and F1 are read together with precision.")
    if abs(thr - 0.5) > 1e-9:
        with st.expander("Same metrics at the default 0.50 threshold"):
            df_show(ev.metrics_table(exp, 0.5)[["Accuracy", "Precision", "Recall (sensitivity)", "F1-score", "ROC-AUC"]].round(3))

    st.subheader("Uncertainty: bootstrap confidence intervals and paired comparison")
    ci, diff = S.get_bootstrap(ctx.exp_key, exp, thr, 1000)
    piv = ci.assign(Value=lambda x: x.apply(lambda r: f"{r['Estimate']:.3f} [{r['CI 2.5%']:.3f}, {r['CI 97.5%']:.3f}]", axis=1)).pivot(index="Metric", columns="Model", values="Value")
    df_show(piv.loc[["Accuracy", "Precision", "Recall (sensitivity)", "F1-score", "ROC-AUC"]])
    st.markdown("**Random Forest minus Logistic Regression (same bootstrap resamples)**")
    df_show(diff.round(3).set_index("Metric"))
    mc = ev.mcnemar_exact(exp, thr)
    st.markdown(
        f"Exact McNemar test on paired errors: RF alone correct on **{mc['only_RF_correct']}** records, LR alone correct on **{mc['only_LR_correct']}**, "
        f"both wrong on {mc['both_wrong']}; p = **{mc['p_value']:.3f}**. With a test set of {len(y)} records, intervals are wide: small differences should not be over-interpreted."
    )

    st.subheader("Confusion matrices")
    c1, c2, c3 = st.columns(3)
    for col, name in zip((c1, c2), M.MODEL_NAMES):
        with col:
            fig_show(P.confusion_heatmap(ev.confusion(exp, name, thr), name))
    with c3:
        fig_show(P.roc_plot(y, exp.proba_test))

    st.subheader("False positives and false negatives")
    name = st.radio("Analyse errors of", M.MODEL_NAMES, index=1, horizontal=True, key="err_model")
    cm = ev.confusion(exp, name, thr)
    tn, fp, fn, tp = cm.ravel()
    st.markdown(
        f"**{name}:** {fn} missed diabetic patients (false negatives, {100 * fn / max(fn + tp, 1):.1f}% of actual positives) and "
        f"{fp} false alarms (false positives, {100 * fp / max(fp + tn, 1):.1f}% of actual negatives)."
    )
    prof = ev.error_profile(exp, name, thr)
    df_show(prof.round(2))
    st.caption("Median feature values per result group (impossible zeros treated as missing). Compare FN with TP and FP with TN: errors tend to be records whose profile resembles the opposite class.")
    labels = ev.outcome_labels(y, exp.proba_test[name], thr)
    feats = st.multiselect("Features to plot by result group", D.FEATURES, default=["Glucose", "BMI", "Age"])
    if feats:
        fig_show(P.error_strip(exp.Xn_test, labels, feats))
    st.markdown("**Do the two models make the same mistakes?**")
    df_show(ev.error_overlap(exp, thr).set_index("Error type"))
    st.markdown("**Does performance differ across groups? (subgroup check)**")
    df_show(ev.subgroup_table(exp, name, thr).set_index("Grouping"))
    st.caption("Subgroups are small; treat gaps as signals to investigate, not as estimates.")

    st.subheader("Choosing the threshold from training data only")
    nm = st.selectbox("Model", M.MODEL_NAMES, index=1, key="thr_model")
    oof = S.get_oof(ctx.exp_key, exp, nm)
    curve = ev.threshold_curve(exp.y_train, oof)
    cc1, cc2 = st.columns([1.2, 1])
    with cc1:
        fig_show(P.threshold_plot(curve, f"{nm}: out-of-fold training predictions"))
    with cc2:
        sug = ev.suggest_thresholds(curve, 0.80)
        st.markdown(f"- Threshold maximising F1: **{sug['max_f1']:.2f}**")
        st.markdown(f"- Highest-precision threshold with recall >= 0.80: **{sug['recall_target'] if sug['recall_target'] is not None else 'none reached'}**")
        st.caption("Computed on out-of-fold predictions from the training set, so choosing from this table does not use the test set.")
    df_show(curve.round(3).set_index("Threshold"))
