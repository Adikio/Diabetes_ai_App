"""Section 7: SHAP and LIME explainability, comparison and LIME stability."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import spearmanr

from . import data as D
from . import explain as xp
from . import plots as P
from . import state as S
from .models import LR_NAME, RF_NAME
from .ui import df_show, disclaimer, fig_show, status_table

CATS = ["TP", "TN", "FP", "FN"]
CAT_TEXT = {
    "TP": "True positive: diabetic, predicted diabetic",
    "TN": "True negative: non-diabetic, predicted non-diabetic",
    "FP": "False positive: non-diabetic, predicted diabetic",
    "FN": "False negative: diabetic, predicted non-diabetic",
}


def _record_table(exp, s, pos) -> pd.DataFrame:
    raw = exp.X_test.iloc[pos]
    used = s["Xte"].iloc[pos]
    imputed = exp.Xn_test.iloc[pos].isna()
    return pd.DataFrame(
        {"Recorded value": raw.values, "Value used by model": used.values, "Imputed?": np.where(imputed.values, "Yes (recorded 0)", "No")},
        index=D.FEATURES,
    )


def _top_phrase(vec, k=3):
    idx = np.argsort(-np.abs(vec))[:k]
    return ", ".join(f"{D.FEATURES[i]} ({'raises' if vec[i] > 0 else 'lowers'})" for i in idx)


def _case_cards(ctx, exp, s, name, sel, W, R2, order):
    proba = exp.proba_test[name]
    for cat in order:
        pos = sel[cat]
        i = list(sel).index(cat)
        idx = exp.X_test.index[pos]
        st.markdown(f"### {cat}: {CAT_TEXT[cat]}")
        st.caption(f"Test record {idx} | true Outcome = {int(exp.y_test.iloc[pos])} | predicted probability of diabetes = {proba[pos]:.3f} | threshold {ctx.thr:.2f}")
        t, a, b = st.columns([0.8, 1.15, 1.05])
        with t:
            df_show(_record_table(exp, s, pos).round(3))
        with a:
            fig_show(P.shap_waterfall(s["sv"][pos], s["base"], s["Xte"].values[pos], f"SHAP ({s['units']})"))
        with b:
            fig_show(P.lime_bar(W[i], s["Xte"].values[pos], f"LIME (local R2 = {R2[i]:.2f})"))
        st.markdown(f"**SHAP main drivers:** {_top_phrase(s['sv'][pos])}  \n**LIME main drivers:** {_top_phrase(W[i])}")
        st.divider()


def explainability(ctx):
    st.header("7. Explainability: SHAP and LIME")
    disclaimer()
    exp, thr = ctx.exp(), ctx.thr
    name = st.radio("Model to explain", [RF_NAME, LR_NAME], horizontal=True, key="xai_model")
    with st.expander("Explanation settings"):
        c = st.columns(4)
        num_samples = c[0].select_slider("LIME perturbation samples", [1000, 2000, 5000, 10000], value=5000)
        n_seeds = c[1].slider("LIME stability: repeated runs", 5, 30, 10)
        n_global = c[2].slider("Records for global SHAP-vs-LIME check", 20, len(exp.X_test), min(40, len(exp.X_test)))
        topk = c[3].slider("Top-k features compared", 1, 5, 3)

    s = S.get_shap(ctx.exp_key, exp, name)
    proba = exp.proba_test[name]
    cases = xp.pick_cases(exp.y_test, proba, thr)

    st.subheader("Selected records (same records explained by SHAP and LIME)")
    st.caption("Defaults are the most characteristic record in each outcome category (most confident TP/FP, lowest-probability TN/FN). Pick others from the lists.")
    sel: dict[str, int] = {}
    cols = st.columns(4)
    for col, cat in zip(cols, CATS):
        opts = cases[cat][:25]
        if not opts:
            col.info(f"No {cat} records at threshold {thr:.2f}")
            continue
        sel[cat] = col.selectbox(
            f"{cat} ({len(cases[cat])} available)", opts,
            format_func=lambda p: f"test row {exp.X_test.index[p]} (p = {proba[p]:.2f})", key=f"sel_{cat}_{name}_{thr}",
        )
    if not sel:
        st.error("No records available for selection.")
        return
    positions = tuple(sel.values())
    order = list(sel)
    W, R2 = S.get_lime_cases(ctx.exp_key, exp, name, positions, ctx.seed, num_samples)

    view = st.radio("View", ["Global SHAP", "Local explanations (SHAP + LIME)", "SHAP vs LIME comparison", "LIME stability test", "Explore any test record"], horizontal=True, key="xai_view")

    # ------------------------------------------------------------------ global
    if view == "Global SHAP":
        st.subheader(f"Global SHAP: {name}")
        st.markdown(
            f"SHAP values are computed on all **{len(s['Xte'])} test records** for the trained {name}. Units: **{s['units']}** "
            f"({'TreeSHAP on the forest; contributions add up to the predicted probability' if name == RF_NAME else 'LinearSHAP; contributions add up to the log-odds'})."
        )
        err = s["add_err"]
        status_table(pd.DataFrame([("SHAP additivity: base value + sum of contributions reproduces the model output", "PASS" if err < 1e-6 else "CHECK", f"max abs error {err:.2e}")],
                                  columns=["Check", "Result", "Evidence"]), col="Result")
        a, b = st.columns([1.2, 1])
        with a:
            fig_show(P.shap_beeswarm(s["sv"], s["Xte"], f"{name}: SHAP summary (beeswarm)"))
        with b:
            fig_show(P.shap_bar(s["sv"], f"{name}: mean |SHAP|", s["units"]))
        rank = pd.DataFrame({"Feature": D.FEATURES, "Mean |SHAP|": np.abs(s["sv"]).mean(axis=0)})
        rank["Rank"] = rank["Mean |SHAP|"].rank(ascending=False).astype(int)
        rank["Direction (rho of value vs SHAP)"] = [spearmanr(s["Xte"].iloc[:, j], s["sv"][:, j]).correlation for j in range(len(D.FEATURES))]
        rank["Reading"] = np.where(rank["Direction (rho of value vs SHAP)"] > 0.2, "higher value -> higher risk",
                                   np.where(rank["Direction (rho of value vs SHAP)"] < -0.2, "higher value -> lower risk", "weak / non-monotonic"))
        df_show(rank.sort_values("Rank").round(3).set_index("Feature"))
        feat = st.selectbox("Dependence plot for", D.FEATURES, key="dep_feat")
        fig_show(P.shap_dependence(s["sv"], s["Xte"], feat))
        st.caption("Colour shows the feature SHAP finds most interacting with the chosen one. Values in imputed fields are medians, so vertical stripes at the median usually mark imputed records.")

    # ------------------------------------------------------------------ local
    elif view.startswith("Local"):
        st.subheader("Local explanations for the selected records")
        _case_cards(ctx, exp, s, name, sel, W, R2, order)

    # ------------------------------------------------------------------ comparison
    elif view.startswith("SHAP vs"):
        st.subheader("SHAP vs LIME")
        st.caption("Magnitudes are on different scales (SHAP: " + s["units"] + "; LIME: change in predicted probability), so the comparison uses ranks and signs, not raw sizes.")
        rows = []
        for i, cat in enumerate(order):
            pos = sel[cat]
            r = xp.compare_vectors(s["sv"][pos], W[i], topk)
            r = {"Case": cat, "Test row": int(exp.X_test.index[pos]), **r, "LIME local R2": round(float(R2[i]), 2)}
            rows.append(r)
        cmp_df = pd.DataFrame(rows).set_index("Case")
        st.markdown("**A. Selected cases (TP / TN / FP / FN)**")
        df_show(cmp_df)

        st.markdown("**B. Direction of contribution per feature (SHAP | LIME; `*` marks a sign disagreement)**")
        dir_tab = {}
        for i, cat in enumerate(order):
            pos = sel[cat]
            col = []
            for j in range(len(D.FEATURES)):
                sv_j, lw_j = s["sv"][pos, j], W[i, j]
                col.append(f"{sv_j:+.3f} | {lw_j:+.3f}" + (" *" if np.sign(sv_j) != np.sign(lw_j) else ""))
            dir_tab[cat] = col
        df_show(pd.DataFrame(dir_tab, index=D.FEATURES))

        st.markdown(f"**C. Consistency over {n_global} randomly chosen test records**")
        pos_g, Wg, R2g = S.get_lime_global(ctx.exp_key, exp, name, n_global, ctx.seed, num_samples)
        Sg = s["sv"][pos_g]
        per = [xp.compare_vectors(Sg[i], Wg[i], topk) for i in range(len(pos_g))]
        jac = np.mean([p["Top-k overlap (Jaccard)"] for p in per])
        same1 = np.mean([p["Same #1 feature"] == "Yes" for p in per])
        sign_all = np.nanmean([p["Sign agreement (all features)"] for p in per])
        sign_top = np.nanmean([p["Sign agreement (top-k union)"] for p in per])
        rho = np.nanmean([p["Rank correlation (|SHAP| vs |LIME|)"] for p in per])
        m = st.columns(5)
        m[0].metric(f"Top-{topk} overlap (Jaccard)", f"{jac:.2f}")
        m[1].metric("Same #1 feature", f"{100 * same1:.0f}%")
        m[2].metric("Sign agreement (all)", f"{100 * sign_all:.0f}%")
        m[3].metric(f"Sign agreement (top-{topk})", f"{100 * sign_top:.0f}%")
        m[4].metric("Mean rank correlation", f"{rho:.2f}")
        grt = xp.global_rank_table(Sg, Wg)
        a, b = st.columns([1, 1])
        with a:
            df_show(grt.round(4).set_index("Feature"))
            rg = spearmanr(grt["Mean |SHAP|"], grt["Mean |LIME|"]).correlation
            st.markdown(f"Spearman correlation of the two global rankings: **{rg:.2f}**. Mean LIME local R2: **{np.mean(R2g):.2f}** (how well LIME's local surrogate fits the model near each record).")
        with b:
            sign_by_feat = pd.DataFrame({"Feature": D.FEATURES, "Records where signs agree %": [100 * np.mean(np.sign(Sg[:, j]) == np.sign(Wg[:, j])) for j in range(len(D.FEATURES))]})
            df_show(sign_by_feat.round(1).set_index("Feature"))
        st.markdown(
            f"""
**Reading the comparison.** The two methods {'agree strongly' if jac >= 0.7 and rho >= 0.6 else 'agree only partly'} on which features matter (top-{topk} overlap {jac:.2f}, rank correlation {rho:.2f})
and {'mostly' if sign_all >= 0.8 else 'only partly'} on direction ({100 * sign_all:.0f}% of feature signs match). Disagreements concentrate on weak features whose contributions sit near zero and on correlated predictors,
where SHAP shares credit while LIME's perturbations break the correlation structure. SHAP is exact for this model class; LIME is a sampled local approximation, so differences are expected.
"""
        )

    # ------------------------------------------------------------------ stability
    elif view.startswith("LIME stability"):
        st.subheader("LIME stability across random seeds")
        st.markdown(
            f"LIME is re-run **{n_seeds} times** per selected record with different random seeds (same model, same record, {num_samples} perturbation samples). "
            "TreeSHAP and LinearSHAP are deterministic, so SHAP has no seed variation to test."
        )
        summ_rows, store = [], {}
        for cat in order:
            Wr, per_feat, summ = S.get_lime_stability(ctx.exp_key, exp, name, sel[cat], n_seeds, num_samples, ctx.seed, topk)
            store[cat] = (Wr, per_feat, summ)
            summ_rows.append({"Case": cat, "Test row": int(exp.X_test.index[sel[cat]]), "Runs": summ["runs"],
                              f"Top-{topk} Jaccard (mean pairwise)": round(summ[f"mean_pairwise_top{topk}_jaccard"], 2),
                              "Rank correlation (mean pairwise)": round(summ["mean_pairwise_rank_spearman"], 2),
                              "Same #1 feature in runs": f"{100 * summ['top1_agreement']:.0f}% ({summ['top1_feature']})",
                              "Mean sign consistency": round(summ["mean_sign_consistency"], 2)})
        df_show(pd.DataFrame(summ_rows).set_index("Case"))
        pick = st.selectbox("Show detail for", order, key="stab_case")
        Wr, per_feat, summ = store[pick]
        a, b = st.columns([1.2, 1])
        with a:
            fig_show(P.lime_stability_box(Wr, f"{pick}: LIME weights over {n_seeds} seeds"))
        with b:
            df_show(per_feat.round(3).set_index("Feature"))
        if st.checkbox("Show the effect of the number of perturbation samples (first selected case)", key="stab_n"):
            rows = []
            for n in [500, 1000, 2000, 5000]:
                _, _, sm = S.get_lime_stability(ctx.exp_key, exp, name, sel[order[0]], n_seeds, n, ctx.seed, topk)
                rows.append({"Perturbation samples": n, f"Top-{topk} Jaccard": round(sm[f"mean_pairwise_top{topk}_jaccard"], 2),
                             "Rank correlation": round(sm["mean_pairwise_rank_spearman"], 2), "Same #1 feature": f"{100 * sm['top1_agreement']:.0f}%",
                             "Sign consistency": round(sm["mean_sign_consistency"], 2)})
            df_show(pd.DataFrame(rows).set_index("Perturbation samples"))
        mean_j = np.mean([r[f"Top-{topk} Jaccard (mean pairwise)"] for r in summ_rows])
        st.markdown(
            f"**Reading the result.** Mean top-{topk} agreement across seeds is **{mean_j:.2f}**: "
            f"{'the same features are selected almost every time' if mean_j >= 0.8 else 'the set of top features shifts between runs, so single LIME explanations should be treated with caution'}. "
            "Weights of weaker or correlated features vary most (see the boxplot spread and sign-consistency column)."
        )

    # ------------------------------------------------------------------ any record
    else:
        st.subheader("Explore any test record")
        n = len(exp.X_test)
        pos = int(st.number_input(f"Position in the test set (0 to {n - 1})", 0, n - 1, 0, key="any_pos"))
        W1, R1 = S.get_lime_cases(ctx.exp_key, exp, name, (pos,), ctx.seed, num_samples)
        lab = xp.outcome_labels(exp.y_test.iloc[[pos]], proba[[pos]], thr)[0]
        st.caption(f"Test record {exp.X_test.index[pos]} | true Outcome = {int(exp.y_test.iloc[pos])} | predicted probability {proba[pos]:.3f} | result at threshold {thr:.2f}: {lab}")
        t, a, b = st.columns([0.8, 1.15, 1.05])
        with t:
            df_show(_record_table(exp, s, pos).round(3))
        with a:
            fig_show(P.shap_waterfall(s["sv"][pos], s["base"], s["Xte"].values[pos], f"SHAP ({s['units']})"))
        with b:
            fig_show(P.lime_bar(W1[0], s["Xte"].values[pos], f"LIME (local R2 = {R1[0]:.2f})"))
        df_show(pd.DataFrame([xp.compare_vectors(s["sv"][pos], W1[0], topk)]))
