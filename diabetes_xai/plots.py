"""Matplotlib / Seaborn figures used by the Streamlit views."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import roc_curve

from .data import FEATURES, TARGET

sns.set_theme(style="whitegrid", context="notebook")
POS, NEG = "#C0392B", "#2471A3"
CLASS_PALETTE = {0: NEG, 1: POS}


def _grid(n, ncols=3, cell=(4.2, 3.2)):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell[0] * ncols, cell[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    return fig, axes


def class_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(5, 3.6))
    counts = df[TARGET].value_counts().sort_index()
    bars = ax.bar(["Non-diabetic (0)", "Diabetic (1)"], counts.values, color=[NEG, POS])
    for b, c in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, c, f"{c}\n({100 * c / counts.sum():.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Records")
    ax.set_title("Class distribution")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    return fig


def histograms(df: pd.DataFrame, by_class: bool = False):
    fig, axes = _grid(len(FEATURES))
    for ax, c in zip(axes, FEATURES):
        if by_class:
            sns.histplot(data=df, x=c, hue=TARGET, palette=CLASS_PALETTE, kde=True, element="step", stat="density", common_norm=False, ax=ax, legend=False)
        else:
            sns.histplot(df[c].dropna(), kde=True, color="#5D6D7E", ax=ax)
        ax.set_title(c)
        ax.set_xlabel("")
    fig.tight_layout()
    return fig


def boxplots(df: pd.DataFrame, by_class: bool = True):
    fig, axes = _grid(len(FEATURES))
    for ax, c in zip(axes, FEATURES):
        if by_class:
            sns.boxplot(data=df, x=TARGET, y=c, hue=TARGET, palette=CLASS_PALETTE, ax=ax, legend=False, fliersize=3)
            ax.set_xticks([0, 1], ["Non-diab.", "Diabetic"])
        else:
            sns.boxplot(y=df[c], color="#AAB7B8", ax=ax, fliersize=3)
        ax.set_title(c)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.tight_layout()
    return fig


def correlation_heatmap(df: pd.DataFrame, method: str = "pearson", include_target: bool = True):
    cols = FEATURES + ([TARGET] if include_target else [])
    corr = df[cols].corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"{method.capitalize()} correlation")
    fig.tight_layout()
    return fig, corr


def target_correlation_bar(df: pd.DataFrame):
    r = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.barh(r.index, r.values, color=[POS if v > 0 else NEG for v in r.values])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("Correlation of each predictor with Outcome")
    ax.set_xlabel("Pearson r")
    fig.tight_layout()
    return fig


def confusion_heatmap(cm: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    pct = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array([[f"{cm[i, j]}\n({100 * pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred: No", "Pred: Yes"], yticklabels=["Actual: No", "Actual: Yes"])
    ax.set_title(title + "\n(row % = share of each actual class)", fontsize=10)
    fig.tight_layout()
    return fig


def roc_plot(y, probas: dict):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for (name, p), col in zip(probas.items(), [NEG, POS]):
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate (recall)")
    ax.set_title("ROC curves (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def threshold_plot(curve: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for col, c in [("Precision", "#27AE60"), ("Recall", POS), ("F1", "#8E44AD"), ("Specificity", NEG)]:
        ax.plot(curve["Threshold"], curve[col], marker="o", ms=3, color=c, label=col)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def error_strip(df_feat: pd.DataFrame, labels: np.ndarray, features: list[str]):
    order = [c for c in ["TP", "TN", "FP", "FN"] if c in set(labels)]
    pal = {"TP": "#1E8449", "TN": "#2471A3", "FP": "#E67E22", "FN": "#C0392B"}
    fig, axes = _grid(len(features), ncols=min(3, len(features)))
    d = df_feat[features].copy()
    d["Result"] = labels
    for ax, c in zip(axes, features):
        sns.boxplot(data=d, x="Result", y=c, order=order, hue="Result", palette=pal, ax=ax, legend=False, fliersize=0)
        sns.stripplot(data=d, x="Result", y=c, order=order, color="k", size=2.5, alpha=0.5, ax=ax)
        ax.set_title(c)
        ax.set_xlabel("")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- explainability
def shap_beeswarm(values, X_display: pd.DataFrame, title: str):
    plt.figure(figsize=(7.5, 4.8))
    shap.summary_plot(values, X_display, show=False, max_display=len(FEATURES))
    fig = plt.gcf()
    fig.suptitle(title, y=1.0, fontsize=11)
    fig.tight_layout()
    return fig


def shap_bar(values, title: str, units: str):
    m = np.abs(values).mean(axis=0)
    order = np.argsort(m)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.barh(np.array(FEATURES)[order], m[order], color="#5D6D7E")
    ax.set_xlabel(f"Mean |SHAP value|  ({units})")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def shap_dependence(values, X_display: pd.DataFrame, feature: str, interaction: str | None = None):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    shap.dependence_plot(feature, values, X_display, interaction_index=interaction, ax=ax, show=False)
    fig.tight_layout()
    return fig


def shap_waterfall(values_row, base, x_row, title: str):
    plt.figure(figsize=(7, 4.6))
    shap.plots.waterfall(
        shap.Explanation(values=np.asarray(values_row), base_values=base, data=np.asarray(x_row), feature_names=FEATURES),
        show=False, max_display=len(FEATURES),
    )
    fig = plt.gcf()
    fig.suptitle(title, y=1.02, fontsize=10)
    return fig


def lime_bar(weights, x_row, title: str):
    order = np.argsort(np.abs(weights))
    labels = [f"{FEATURES[i]} = {x_row[i]:.3g}" for i in order]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(labels, np.asarray(weights)[order], color=[POS if w > 0 else NEG for w in np.asarray(weights)[order]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("LIME weight (red -> towards diabetic, blue -> towards non-diabetic)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def lime_stability_box(W: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    d = pd.DataFrame(W, columns=FEATURES).melt(var_name="Feature", value_name="LIME weight")
    order = pd.DataFrame(W, columns=FEATURES).abs().mean().sort_values(ascending=False).index
    sns.boxplot(data=d, y="Feature", x="LIME weight", order=order, color="#AED6F1", ax=ax, fliersize=2)
    sns.stripplot(data=d, y="Feature", x="LIME weight", order=order, color="k", size=2.5, alpha=0.5, ax=ax)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def heat_table(df: pd.DataFrame, title: str, cmap="viridis", fmt=".2f", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(max(5, 1.0 * df.shape[1] + 2), 0.55 * df.shape[0] + 1.6))
    sns.heatmap(df, annot=True, fmt=fmt, cmap=cmap, vmin=vmin, vmax=vmax, cbar=False, ax=ax, linewidths=0.5)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig
