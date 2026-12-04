"""Sections 1-4: provenance, inspection, preprocessing pipeline, EDA."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from . import data as D
from . import plots as P
from . import state as S
from .ui import df_show, disclaimer, fig_show, status_table


# =========================================================================== 1. provenance
def provenance(ctx):
    st.header("1. Provenance, licence and anonymisation")
    disclaimer()
    df, meta = ctx.df, ctx.meta

    st.subheader("Dataset as supplied")
    st.markdown(
        f"""
- **File:** `diabetes.csv` (loaded from `{meta['source']}`)
- **Described as:** clinical and demographic patient records for binary diabetes classification and explainable-AI research; one row per patient, 8 predictors plus the target `Outcome` (0 = non-diabetic, 1 = diabetic).
- **Declared source:** Mendeley Data (per the module brief).
- **Records used by this app:** exactly the {len(df)} rows and 9 columns of this file. No other data, simulated records or sample rows are used anywhere in the app.
"""
    )

    st.subheader("Record the provenance details from the Mendeley Data page")
    st.caption("The supplied description does not state a licence, DOI, collection method or consent basis. Copy these from the dataset's Mendeley Data page; they feed the checklist and the exported report.")
    c1, c2 = st.columns(2)
    doi = c1.text_input("Mendeley Data DOI / URL", key="prov_doi")
    lic = c1.text_input("Licence stated on the record (e.g. CC BY 4.0)", key="prov_lic")
    cite = c2.text_input("Original data source / citation", key="prov_cite")
    ethics = c2.text_input("Ethics / consent statement on the record", key="prov_ethics")

    lin = D.lineage_check(df)
    st.subheader("Lineage check (data-driven)")
    lt = pd.DataFrame(
        [
            ("Nine variables match the classic Pima-style diabetes schema", "PASS" if lin["schema_matches_pima"] else "FAIL"),
            ("Row count equals 768", "PASS" if lin["shape_matches_pima"] else "NO MATCH"),
            ("Diabetic count equals 268 (34.9%)", "PASS" if lin["class_counts_match_pima"] else "NO MATCH"),
        ],
        columns=["Observation", "Result"],
    )
    status_table(lt)
    if lin["likely_pima_derived"]:
        st.warning(
            "Variables, size and class counts are all consistent with the widely circulated **Pima Indians Diabetes Database** "
            "(US National Institute of Diabetes and Digestive and Kidney Diseases; women of Pima heritage aged 21 and over). "
            "The Mendeley description does not say so. If this file is a re-upload, cite the original source as well as the Mendeley record "
            "and state the population limitation in the report (it limits who the findings can apply to)."
        )
    else:
        st.info("Row count and class split do not match the classic 768-row dataset, so the app cannot tell whether this file is derived from it. Confirm lineage on the Mendeley record.")

    st.subheader("Anonymisation screen (data-driven)")
    status_table(D.anonymisation_checks(df, meta), col="Result")
    st.caption(
        "This screen inspects column names, types and quasi-identifier uniqueness. It cannot prove anonymisation: "
        "the data owner's statement on the Mendeley record is the authority."
    )

    st.subheader("Provenance and governance checklist")
    rows = [
        ("Dataset DOI / URL recorded", "PASS" if doi.strip() else "TO CONFIRM", doi.strip() or "enter above"),
        ("Licence recorded and compatible with academic re-use", "PASS" if lic.strip() else "TO CONFIRM", lic.strip() or "enter above"),
        ("Original data source cited", "PASS" if cite.strip() else ("FLAG" if lin["likely_pima_derived"] else "TO CONFIRM"), cite.strip() or "enter above"),
        ("Ethics / consent basis documented by the data owner", "PASS" if ethics.strip() else "TO CONFIRM", ethics.strip() or "enter above"),
        ("Required schema present (8 predictors + Outcome)", "PASS", "validated on load"),
        ("Direct identifiers absent", "PASS" if all(r == "PASS" for r in D.anonymisation_checks(df, meta).iloc[:2]["Result"]) else "CHECK", "column-name and type screen"),
        ("Population, collection period and diagnostic criteria stated", "TO CONFIRM", "not given in the supplied description"),
    ]
    status_table(pd.DataFrame(rows, columns=["Item", "Result", "Evidence"]), col="Result")


# =========================================================================== 2. inspection
def inspection(ctx):
    st.header("2. Data inspection")
    disclaimer()
    df = ctx.df
    ov = D.overview(df)
    c = st.columns(6)
    for col, (k, v) in zip(c, [("Rows", ov["rows"]), ("Columns", ov["columns"]), ("Predictors", ov["predictors"]),
                                ("Missing cells (NaN)", ov["missing_cells"]), ("Duplicate rows", ov["duplicate_rows"]), ("Memory (KB)", ov["memory_kb"])]):
        col.metric(k, v)

    st.subheader("Variable types and ranges")
    df_show(D.dtype_table(df).set_index("Variable"))
    st.subheader("Descriptive statistics (raw values, zeros included)")
    desc = df[D.FEATURES].describe().T
    desc["skew"] = df[D.FEATURES].skew()
    df_show(desc.round(3))

    left, right = st.columns(2)
    with left:
        st.subheader("Missing values (explicit NaN)")
        df_show(D.missing_table(df))
        st.subheader("Duplicates")
        di = D.duplicate_info(df)
        df_show(pd.DataFrame({"Check": list(di.keys()), "Count": list(di.values())}).set_index("Check"))
        st.caption("Exact duplicates are dropped before the split when the sidebar option is on, so the same record cannot appear in both train and test.")
    with right:
        st.subheader("Class balance")
        cb = D.class_balance(df)
        df_show(cb.set_index("Class"))
        ratio = cb["Count"].max() / cb["Count"].min()
        st.caption(f"Imbalance ratio {ratio:.2f} : 1. Moderate imbalance: handled with stratified splits, class_weight in the tuning grid, and recall/F1/ROC-AUC instead of accuracy alone.")

    st.subheader("Zeros in clinically impossible places")
    zt = D.zero_table(df)
    df_show(zt.set_index("Variable"))
    zz = D.rows_with_any_invalid_zero(df)
    st.markdown(
        f"**{zz['rows_with_at_least_one_invalid_zero']}** of {len(df)} rows ({100 * zz['rows_with_at_least_one_invalid_zero'] / len(df):.1f}%) hold at least one impossible zero; "
        f"{zz['rows_with_two_or_more']} hold two or more; {zz['rows_with_three_or_more']} hold three or more."
    )

    st.subheader("Unlikely values and outliers")
    df_show(D.plausibility_table(df).set_index("Variable"))
    st.caption("Screening ranges are analyst-defined and used only to flag values, never to delete rows. Tukey outliers are reported excluding the invalid zeros so they do not distort the quartiles.")

    st.subheader("Decision: how zeros are treated, and why")
    z = zt.set_index("Variable")
    rows = []
    why = {
        "Glucose": "A plasma glucose of 0 is incompatible with a living patient: a recording or entry artefact.",
        "BloodPressure": "A diastolic pressure of 0 mm Hg is not physiologically possible.",
        "SkinThickness": "A 0 mm triceps skinfold is not physical; the large share suggests the measurement was not taken.",
        "Insulin": "A 0 mu U/ml 2-hour serum insulin is implausible; the very large share indicates a test that was not performed.",
        "BMI": "A BMI of 0 would need zero weight or infinite height.",
    }
    for col in D.ZERO_INVALID:
        rows.append({"Variable": col, "Zeros": int(z.loc[col, "Zeros"]), "Share %": z.loc[col, "Zeros %"],
                     "Treatment": "Recode 0 -> NaN, then median imputation (fitted on training data only)", "Justification": why[col]})
    for col in ["Pregnancies"]:
        rows.append({"Variable": col, "Zeros": int(z.loc[col, "Zeros"]), "Share %": z.loc[col, "Zeros %"], "Treatment": "Keep as is",
                     "Justification": "0 pregnancies is a valid count."})
    df_show(pd.DataFrame(rows).set_index("Variable"))
    n_any = zz["rows_with_at_least_one_invalid_zero"]
    st.markdown(
        f"""
**Why not delete rows?** That would remove {n_any} rows ({100 * n_any / len(df):.1f}% of the data) from a small dataset and could bias what remains,
because the diabetic rate differs between records with and without a zero (see the last two columns of the zero table).

**Why median, not mean?** The distributions are right-skewed (skew above), so the median is robust to the long tails; it is learned from the training set only.

**Why not a model-based imputer (KNN / iterative)?** With a few hundred rows the extra complexity adds variance and more ways to leak; the sensitivity check below shows whether it is needed.

**Known limitation.** Single median imputation understates uncertainty and compresses variance, most strongly for Insulin and SkinThickness. Explanations for imputed values must be read with that in mind (imputed fields are flagged in the explainability section).
"""
    )

    if st.checkbox("Run the zero-handling sensitivity analysis (training-set cross-validation, ROC-AUC)", key="run_sens"):
        res = S.get_zero_sensitivity(ctx.data_key, ctx.df, ctx.seed, ctx.cv, ctx.dedup)
        df_show(res.set_index("Scenario"))
        st.caption("Uses training rows only. If scenario B is no worse than A, recoding is not harming predictive performance while removing physiologically impossible inputs.")


# =========================================================================== 3. preprocessing
def preprocessing(ctx):
    st.header("3. Data preparation pipeline")
    disclaimer()
    Xtr, Xte, ytr, yte = ctx.split()

    st.subheader("Order of operations (leakage-safe)")
    st.graphviz_chart(
        """
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EAF2F8", fontname="Helvetica"];
  raw [label="diabetes.csv\\n(768 rows)"];
  dedup [label="Drop exact\\nduplicates"];
  split [label="Stratified 80:20 split\\non Outcome"];
  train [label="TRAIN 80%", fillcolor="#D5F5E3"]; test [label="TEST 20%\\n(locked)", fillcolor="#FADBD8"];
  zero [label="Rule: 0 -> NaN\\n(5 columns)"];
  imp [label="Median imputer\\nFIT on train"];
  sc [label="StandardScaler\\nFIT on train (LR only)"];
  cv [label="Stratified k-fold CV\\n+ grid search"];
  fin [label="Final evaluation\\n(test, once)"];
  raw -> dedup -> split; split -> train; split -> test;
  train -> zero -> imp -> sc -> cv -> fin; test -> fin [style=dashed, label="transform only"];
}
""".replace("(768 rows)", f"({len(ctx.df)} rows)")
    )
    st.markdown(
        """
1. Exact duplicates are removed, then the **split happens first**, before any statistic is learned.
2. Zeros to NaN is a fixed rule, not learned from data, so it is applied identically to train and test.
3. The imputer and scaler live **inside scikit-learn `Pipeline` objects**, so during cross-validation they are re-fitted on each training fold and never see the validation fold.
4. Logistic Regression receives standardised features; Random Forest receives imputed but unscaled features (trees are scale-invariant).
5. The test set is touched once, for the final evaluation.
"""
    )

    st.subheader("Split summary (80:20, stratified on Outcome)")
    t = pd.DataFrame(
        {
            "Records": [len(Xtr), len(Xte), len(Xtr) + len(Xte)],
            "Diabetic": [int(ytr.sum()), int(yte.sum()), int(ytr.sum() + yte.sum())],
            "Diabetic %": [round(100 * ytr.mean(), 2), round(100 * yte.mean(), 2), round(100 * (ytr.sum() + yte.sum()) / (len(ytr) + len(yte)), 2)],
        },
        index=["Train", "Test", "Total"],
    )
    t["Share of data %"] = (100 * t["Records"] / t.loc["Total", "Records"]).round(1)
    df_show(t)

    Xn_tr, Xn_te = D.zeros_to_nan(Xtr), D.zeros_to_nan(Xte)
    st.subheader("Missing values after the zero rule")
    df_show(pd.DataFrame({"Train NaN": Xn_tr.isna().sum(), "Train %": (100 * Xn_tr.isna().mean()).round(1),
                          "Test NaN": Xn_te.isna().sum(), "Test %": (100 * Xn_te.isna().mean()).round(1)}).loc[D.ZERO_INVALID])

    st.subheader("What the preprocessing learns (training data only)")
    imp = SimpleImputer(strategy="median").fit(Xn_tr)
    Xi_tr = pd.DataFrame(imp.transform(Xn_tr), columns=D.FEATURES)
    Xi_te = pd.DataFrame(imp.transform(Xn_te), columns=D.FEATURES)
    sc = StandardScaler().fit(Xi_tr)
    learned = pd.DataFrame(
        {
            "Imputer median (train)": imp.statistics_,
            "Median if test were included": pd.concat([Xn_tr, Xn_te]).median().values,
            "Scaler mean (train)": sc.mean_,
            "Scaler SD (train)": sc.scale_,
        },
        index=D.FEATURES,
    )
    df_show(learned.round(3))
    chk = pd.DataFrame(
        {
            "Train mean after scaling": pd.DataFrame(sc.transform(Xi_tr), columns=D.FEATURES).mean().round(6),
            "Test mean after scaling": pd.DataFrame(sc.transform(Xi_te), columns=D.FEATURES).mean().round(3),
            "Train SD after scaling": pd.DataFrame(sc.transform(Xi_tr), columns=D.FEATURES).std(ddof=0).round(3),
            "Test SD after scaling": pd.DataFrame(sc.transform(Xi_te), columns=D.FEATURES).std(ddof=0).round(3),
        }
    )
    df_show(chk)
    st.caption("Train columns are exactly mean 0 / SD 1; test columns are close to, but not exactly, 0 / 1. That small deviation is the visible proof that the test set did not influence the scaler. The automated PASS/FAIL leakage audit on the fitted models is in section 5.")


# =========================================================================== 4. EDA
def _vif(X: pd.DataFrame) -> pd.DataFrame:
    Xi = X[D.FEATURES].fillna(X[D.FEATURES].median())
    Z = (Xi - Xi.mean()) / Xi.std(ddof=0)
    rows = []
    for c in D.FEATURES:
        others = [f for f in D.FEATURES if f != c]
        r2 = LinearRegression().fit(Z[others], Z[c]).score(Z[others], Z[c])
        rows.append({"Feature": c, "R2 vs other predictors": r2, "VIF": 1 / (1 - r2) if r2 < 1 else np.inf})
    out = pd.DataFrame(rows)
    out["Flag"] = np.where(out["VIF"] >= 5, "HIGH", np.where(out["VIF"] >= 2.5, "MODERATE", "LOW"))
    return out


def eda(ctx):
    st.header("4. Exploratory data analysis")
    disclaimer()
    c1, c2 = st.columns(2)
    scope = c1.radio("Data used", ["Training set only (recommended)", "Full dataset (descriptive only)"], horizontal=True)
    as_nan = c2.checkbox("Show impossible zeros as missing (recommended)", value=True)
    if scope.startswith("Training"):
        Xtr, _, ytr, _ = ctx.split()
        d = Xtr.copy()
        d[D.TARGET] = ytr.values
    else:
        d = ctx.df.drop_duplicates().copy() if ctx.dedup else ctx.df.copy()
    if as_nan:
        d[D.FEATURES] = D.zeros_to_nan(d[D.FEATURES])
    st.caption(f"{len(d)} records shown. Using the training set only means EDA cannot influence decisions with information from the test set.")

    st.subheader("Descriptive statistics")
    desc = d[D.FEATURES].describe().T
    desc["skew"] = d[D.FEATURES].skew()
    desc["kurtosis"] = d[D.FEATURES].kurt()
    desc["missing %"] = (100 * d[D.FEATURES].isna().mean()).round(1)
    df_show(desc.round(3))
    st.markdown("**Mean by class**")
    df_show(d.groupby(D.TARGET)[D.FEATURES].mean().T.rename(columns={0: "Non-diabetic", 1: "Diabetic"}).assign(Difference=lambda x: x["Diabetic"] - x["Non-diabetic"]).round(3))

    st.subheader("Class distribution")
    a, b = st.columns([1, 1])
    with a:
        fig_show(P.class_distribution(d))
    with b:
        cb = D.class_balance(d)
        df_show(cb.set_index("Class"))
        minority = cb["Percent"].min()
        st.markdown(
            f"Minority class = **{minority:.1f}%** of records. This is a moderate imbalance, so accuracy alone is misleading "
            f"(always predicting 'non-diabetic' would score {100 - minority:.1f}%). Recall, precision, F1 and ROC-AUC are used alongside accuracy."
        )

    st.subheader("Histograms")
    by_cls = st.checkbox("Split histograms by class", value=False, key="hist_cls")
    fig_show(P.histograms(d, by_class=by_cls))
    st.subheader("Boxplots")
    by_cls_b = st.checkbox("Split boxplots by class", value=True, key="box_cls")
    fig_show(P.boxplots(d, by_class=by_cls_b))

    st.subheader("Correlation analysis")
    method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
    l, r = st.columns([1.3, 1])
    with l:
        fig, corr = P.correlation_heatmap(d, method)
        fig_show(fig)
    with r:
        fig_show(P.target_correlation_bar(d))

    st.subheader("Correlated predictors (collinearity check)")
    thr = st.slider("Flag predictor pairs with |r| at or above", 0.3, 0.9, 0.5, 0.05)
    fc = corr.loc[D.FEATURES, D.FEATURES]
    pairs = [(a, b, fc.loc[a, b]) for i, a in enumerate(D.FEATURES) for b in D.FEATURES[i + 1:] if abs(fc.loc[a, b]) >= thr]
    pairs.sort(key=lambda t: -abs(t[2]))
    if pairs:
        df_show(pd.DataFrame(pairs, columns=["Predictor A", "Predictor B", f"{method} r"]).round(3).set_index("Predictor A"))
    else:
        st.success(f"No predictor pair reaches |r| >= {thr}.")
    vif = _vif(d[D.FEATURES])
    df_show(vif.round(3).set_index("Feature"))
    high = vif[vif["Flag"] != "LOW"]["Feature"].tolist()
    st.markdown(
        f"""
**Reading this.** {f'{len(pairs)} predictor pair(s) reach |r| >= {thr}.' if pairs else f'No predictor pair reaches |r| >= {thr}.'}
A VIF of 5 or more means a predictor is largely explained by the others (2.5 or more is moderate); flagged here: {', '.join(high) if high else 'none'}.
When predictors are correlated, **permutation importance can understate each of them, SHAP splits credit between them, and LIME weights can change between runs**
because its perturbed samples break the correlation structure. Explanations in section 7 are therefore reported at the level of feature groups where relevant and are tested for stability.
Tree models tolerate collinearity for prediction; Logistic Regression coefficients become less stable, which is why L2 regularisation (C) is tuned.
"""
    )
