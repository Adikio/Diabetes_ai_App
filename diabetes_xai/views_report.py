"""Sections 8-9: critical analysis and export."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import spearmanr

from . import data as D
from . import evaluation as ev
from . import explain as xp
from . import models as M
from . import state as S
from .models import LR_NAME, RF_NAME
from .ui import DISCLAIMER, df_show, disclaimer, status_table


def _complexity(exp) -> pd.DataFrame:
    lr = exp.searches[LR_NAME].best_estimator_
    rf = exp.searches[RF_NAME].best_estimator_
    trees = rf.named_steps["clf"].estimators_
    nodes = int(sum(t.tree_.node_count for t in trees))
    depth = float(np.mean([t.tree_.max_depth for t in trees]))

    def latency(model):
        t0 = time.perf_counter()
        for _ in range(10):
            model.predict_proba(exp.Xn_test)
        return (time.perf_counter() - t0) / 10 * 1000

    return pd.DataFrame(
        {
            LR_NAME: {"Learned parameters": len(D.FEATURES) + 1, "Structure": "1 linear equation (8 coefficients + intercept)",
                      "Tuning time (s)": round(exp.fit_seconds[LR_NAME], 1), "Prediction time, whole test set (ms)": round(latency(lr), 2)},
            RF_NAME: {"Learned parameters": nodes, "Structure": f"{len(trees)} trees, mean depth {depth:.1f}, {nodes} nodes in total",
                      "Tuning time (s)": round(exp.fit_seconds[RF_NAME], 1), "Prediction time, whole test set (ms)": round(latency(rf), 2)},
        }
    ).astype(str)


def critical(ctx):
    st.header("8. Critical analysis")
    disclaimer()
    exp, thr = ctx.exp(), ctx.thr
    ci, diff = S.get_bootstrap(ctx.exp_key, exp, thr, 1000)
    mc = ev.mcnemar_exact(exp, thr)
    d = diff.set_index("Metric")
    cvt = M.cv_summary_table(exp).set_index("Model")

    # ------------------------------------------------------------------ A
    st.subheader("A. Does Random Forest gain enough over Logistic Regression to justify its complexity?")
    keep = d.loc[["ROC-AUC", "F1-score", "Recall (sensitivity)", "Precision", "Accuracy"]].round(3)
    df_show(keep)
    st.markdown("**Cost of the extra complexity**")
    df_show(_complexity(exp))
    auc = d.loc["ROC-AUC"]
    f1 = d.loc["F1-score"]
    rec = d.loc["Recall (sensitivity)"]
    sig_auc = auc["CI excludes 0?"] == "Yes"
    sig_f1 = f1["CI excludes 0?"] == "Yes"
    direction = "higher" if auc["RF minus LR"] > 0 else "lower"
    st.markdown(
        f"""
**Evidence-based reading (threshold {thr:.2f}).**
- RF's test ROC-AUC is {abs(auc['RF minus LR']):.3f} {direction} than LR's (95% bootstrap CI {auc['CI 2.5%']:.3f} to {auc['CI 97.5%']:.3f}); the interval {'excludes' if sig_auc else 'includes'} zero.
- F1 difference {f1['RF minus LR']:+.3f} (CI {f1['CI 2.5%']:.3f} to {f1['CI 97.5%']:.3f}); recall difference {rec['RF minus LR']:+.3f} (CI {rec['CI 2.5%']:.3f} to {rec['CI 97.5%']:.3f}).
- McNemar exact test on paired errors: p = {mc['p_value']:.3f} ({'a detectable difference in errors' if mc['p_value'] < 0.05 else 'no detectable difference in errors'}).
- Cross-validated ROC-AUC on training data: LR {cvt.loc[LR_NAME, 'CV roc_auc']}, RF {cvt.loc[RF_NAME, 'CV roc_auc']}.

**Judgement.** {'The gain is statistically distinguishable, so it must be weighed against the loss of a one-line, directly readable model and the need for post-hoc explanations.' if (sig_auc or sig_f1 or mc['p_value'] < 0.05) and auc['RF minus LR'] > 0 else 'The gain is not distinguishable from noise on this test set, or it favours Logistic Regression. With similar performance, the simpler and directly interpretable baseline is the better default: it needs no post-hoc explainer, its coefficients can be audited, and it is cheaper to maintain.'}
Complexity also adds cost that is not in the metrics: a harder audit trail, dependence on SHAP/LIME approximations to explain individual decisions, and more tuning choices. On a test set of {len(exp.y_test)} records, the confidence intervals are wide, so a single split cannot settle the question; repeated cross-validation or an external validation set would be needed.
"""
    )

    # ------------------------------------------------------------------ B
    st.subheader("B. Do SHAP and LIME make the complex model understandable?")
    s_rf = S.get_shap(ctx.exp_key, exp, RF_NAME)
    pos_g, Wg, R2g = S.get_lime_global(ctx.exp_key, exp, RF_NAME, min(40, len(exp.X_test)), ctx.seed, 5000)
    Sg = s_rf["sv"][pos_g]
    per = [xp.compare_vectors(Sg[i], Wg[i], 3) for i in range(len(pos_g))]
    jac = float(np.mean([p["Top-k overlap (Jaccard)"] for p in per]))
    sign = float(np.nanmean([p["Sign agreement (all features)"] for p in per]))
    rho = float(np.nanmean([p["Rank correlation (|SHAP| vs |LIME|)"] for p in per]))
    mid = int(np.argsort(np.abs(exp.proba_test[RF_NAME] - thr))[0])           # record closest to the decision boundary
    _, _, stab = S.get_lime_stability(ctx.exp_key, exp, RF_NAME, mid, 10, 5000, ctx.seed, 3)
    lr_coef = M.lr_coefficients(exp).set_index("Feature").loc[D.FEATURES]
    rank_agree = spearmanr(np.abs(s_rf["sv"]).mean(axis=0), np.abs(lr_coef["Coefficient (per 1 SD)"])).correlation
    ev_tab = pd.DataFrame(
        [
            ("SHAP additivity (explanation reproduces the model output)", f"max error {s_rf['add_err']:.1e}", "PASS" if s_rf["add_err"] < 1e-6 else "CHECK"),
            ("SHAP vs LIME: top-3 overlap (40 test records)", f"{jac:.2f}", "PASS" if jac >= 0.7 else "CHECK"),
            ("SHAP vs LIME: sign agreement", f"{100 * sign:.0f}%", "PASS" if sign >= 0.8 else "CHECK"),
            ("SHAP vs LIME: rank correlation", f"{rho:.2f}", "PASS" if rho >= 0.6 else "CHECK"),
            ("LIME mean local R2 (surrogate fit)", f"{np.mean(R2g):.2f}", "PASS" if np.mean(R2g) >= 0.5 else "CHECK"),
            ("LIME stability on a borderline record: top-3 Jaccard over 10 seeds", f"{stab['mean_pairwise_top3_jaccard']:.2f}", "PASS" if stab["mean_pairwise_top3_jaccard"] >= 0.8 else "CHECK"),
            ("RF global SHAP ranking agrees with LR coefficient ranking (Spearman)", f"{rank_agree:.2f}", "PASS" if rank_agree >= 0.6 else "CHECK"),
        ],
        columns=["Evidence", "Value", "Result"],
    )
    status_table(ev_tab, col="Result")
    st.markdown(
        f"""
**Judgement.** SHAP gives a consistent, additive account of what drove each Random Forest prediction, and the features it highlights {'broadly match' if rank_agree >= 0.6 else 'only partly match'} the simple Logistic Regression's story,
which is reassuring evidence that the forest is not relying on something wildly different. LIME is {'reasonably' if jac >= 0.7 else 'only partly'} consistent with SHAP and its stability on a borderline record is {'high' if stab['mean_pairwise_top3_jaccard'] >= 0.8 else 'limited'}.
Even so, the methods make the model **describable, not transparent**: they summarise behaviour around a point, they depend on a background sample (SHAP) or a perturbation scheme (LIME), they are less reliable for correlated predictors, and they explain the imputed values as if they were measurements.
Explanations should be treated as hypotheses about model behaviour, to be checked, not as proof of how the model reasons.
"""
    )

    # ------------------------------------------------------------------ C
    st.subheader("C. Bias and limitations")
    nm = st.radio("Subgroup performance for", M.MODEL_NAMES, index=1, horizontal=True, key="crit_model")
    df_show(ev.subgroup_table(exp, nm, thr).set_index("Grouping"))
    lin = D.lineage_check(ctx.df)
    n_any = D.rows_with_any_invalid_zero(ctx.df)["rows_with_at_least_one_invalid_zero"]
    zt = D.zero_table(ctx.df).set_index("Variable")
    st.markdown(
        f"""
- **Representativeness.** {'The data is consistent with the Pima Indians Diabetes Database (one specific population of adult women), so results cannot be assumed to hold for men, other ethnic groups, children or other health systems.' if lin['likely_pima_derived'] else 'The description does not say whom the data represents; applicability to other populations is unknown.'}
- **Small sample.** {len(ctx.df)} records ({len(exp.X_test)} in the test set) give wide confidence intervals and subgroups with very few cases; subgroup gaps above are indicative only.
- **Missingness.** {n_any} records ({100 * n_any / len(ctx.df):.1f}%) contain at least one impossible zero. Insulin has {zt.loc['Insulin', 'Zeros %']}% and SkinThickness {zt.loc['SkinThickness', 'Zeros %']}% zeros; median imputation hides this uncertainty, and explanations then partly describe the imputation rule.
- **Label definition.** How `Outcome` was defined (which test, which threshold, over what time) is not stated, so label noise cannot be assessed.
- **Cross-sectional design and single split.** Performance comes from one train/test split with no external validation; no calibration or temporal validation was done.
- **Imbalance and threshold.** Precision, recall and the confusion matrix depend on the study's prevalence ({100 * ctx.df[D.TARGET].mean():.1f}%) and on the chosen threshold; both change in real screening settings.
- **Correlated predictors** (section 4) reduce the reliability of feature-level explanations.
- **Proxy and fairness risk.** Age and pregnancy count correlate with the outcome and may act as proxies for other factors; no protected-attribute fairness audit is possible with the variables provided.
"""
    )

    # ------------------------------------------------------------------ D
    st.subheader("D. Explanations are associational, not causal")
    st.markdown(
        """
SHAP and LIME describe how the **model's output** changes with its inputs; they do not show that changing a feature would change a patient's risk.
- A large positive SHAP value for Glucose means the model uses high glucose to predict diabetes. Glucose is also part of the diagnostic definition, so this is partly circular, not a causal pathway.
- Age, BMI, pregnancies and family history are correlated with each other and with unmeasured factors (diet, activity, socioeconomic status); the model attributes effects to whichever correlated variable is available.
- Imputed values are not measurements: an explanation involving a median-filled Insulin describes the rule, not the patient.
- 'What would change the prediction' is not 'what would change the outcome'. Treating a feature as a lever (for example, lowering BMI in the model) is a causal claim that this analysis cannot support.
"""
    )

    # ------------------------------------------------------------------ E
    st.subheader("E. Required statements")
    st.error(
        "**Not clinical validation.** The models were assessed on one retrospective, public dataset with an internal hold-out set. "
        "No prospective, external, calibration or clinical-utility validation has been performed.\n\n"
        "**Not a substitute for clinical judgement.** The outputs must not be used to diagnose, screen, rule out or treat any patient. "
        "Any clinical use would require independent validation, regulatory review and clinician oversight."
    )


# =========================================================================== 9. export
def export(ctx):
    st.header("9. Export results")
    disclaimer()
    exp, thr = ctx.exp(), ctx.thr
    mt = ev.metrics_table(exp, thr).round(4)
    ci, diff = S.get_bootstrap(ctx.exp_key, exp, thr, 1000)

    pred = pd.DataFrame({"test_row": exp.X_test.index, "true_outcome": exp.y_test.values})
    for n in M.MODEL_NAMES:
        pred[f"{n} probability"] = exp.proba_test[n]
        pred[f"{n} prediction@{thr:.2f}"] = (exp.proba_test[n] >= thr).astype(int)
        pred[f"{n} result"] = ev.outcome_labels(exp.y_test, exp.proba_test[n], thr)
    shap_frames = []
    for n in M.MODEL_NAMES:
        s = S.get_shap(ctx.exp_key, exp, n)
        f = pd.DataFrame(s["sv"], columns=[f"SHAP {c}" for c in D.FEATURES])
        f.insert(0, "model", n)
        f.insert(1, "test_row", exp.X_test.index)
        shap_frames.append(f)
    shap_df = pd.concat(shap_frames, ignore_index=True)

    lines = [
        "# Diabetes prediction with SHAP and LIME: run summary",
        "",
        f"> {DISCLAIMER}",
        "",
        "## Data and settings",
        f"- Source file: {ctx.meta['source']}; records: {len(ctx.df)} ({int(ctx.df[D.TARGET].sum())} diabetic)",
        f"- Provenance recorded: DOI {st.session_state.get('prov_doi') or 'not entered'}; licence {st.session_state.get('prov_lic') or 'not entered'}",
        f"- Split: 80:20 stratified, random_state {ctx.seed}; train {len(exp.X_train)}, test {len(exp.X_test)}; duplicates dropped: {ctx.dedup}",
        f"- Tuning: {ctx.cv}-fold stratified CV on training data, optimised for {ctx.primary}; decision threshold {thr:.2f}",
        "- Impossible zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI recoded to NaN; median imputation and scaling fitted on training data only",
        "",
        "## Selected hyper-parameters",
        M.best_params_table(exp).to_markdown(index=False),
        "",
        "## Test-set metrics",
        mt[["Accuracy", "Precision", "Recall (sensitivity)", "Specificity", "F1-score", "ROC-AUC", "PR-AUC"]].to_markdown(),
        "",
        "## Random Forest minus Logistic Regression (paired bootstrap, 95% CI)",
        diff.round(3).to_markdown(index=False),
        "",
        "## Leakage audit",
        M.leakage_audit(exp).to_markdown(index=False),
        "",
        "Explanations are associational, not causal. This is not clinical validation and does not replace clinical judgement.",
    ]
    report = "\n".join(lines)

    c = st.columns(4)
    c[0].download_button("Metrics (CSV)", mt.to_csv().encode(), "test_metrics.csv", "text/csv")
    c[1].download_button("Test predictions (CSV)", pred.to_csv(index=False).encode(), "test_predictions.csv", "text/csv")
    c[2].download_button("SHAP values (CSV)", shap_df.to_csv(index=False).encode(), "shap_values_test.csv", "text/csv")
    c[3].download_button("Run summary (Markdown)", report.encode(), "run_summary.md", "text/markdown")
    st.subheader("Preview of the run summary")
    st.markdown(report)
