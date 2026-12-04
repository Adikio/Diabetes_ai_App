"""Diabetes prediction with explainable AI: Logistic Regression vs Random Forest, SHAP and LIME.

Run:  streamlit run app.py
Data: only the user-supplied diabetes.csv is used (place it next to this file or in ./data/, or upload it in the sidebar).
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from diabetes_xai import data as D
from diabetes_xai import state as S
from diabetes_xai import views_data as VD
from diabetes_xai import views_model as VM
from diabetes_xai import views_report as VR
from diabetes_xai import views_xai as VX
from diabetes_xai.ui import DISCLAIMER

st.set_page_config(page_title="Diabetes XAI: LR vs RF with SHAP and LIME", layout="wide")

SECTIONS = [
    "1. Provenance and anonymisation",
    "2. Data inspection",
    "3. Preparation pipeline",
    "4. Exploratory data analysis",
    "5. Models and tuning",
    "6. Evaluation",
    "7. Explainability (SHAP and LIME)",
    "8. Critical analysis",
    "9. Export",
]

# --------------------------------------------------------------------------- sidebar
st.sidebar.title("Diabetes XAI")
st.sidebar.caption(DISCLAIMER)

st.sidebar.subheader("Data")
uploaded = st.sidebar.file_uploader("diabetes.csv", type=["csv"], help="Optional: upload the file instead of placing it next to app.py")
path = D.locate_dataset()
if uploaded is not None:
    source = uploaded
elif path is not None:
    source = path
else:
    source = None

if source is None:
    st.title("Diabetes prediction with explainable AI")
    st.error(
        "diabetes.csv was not found. Put your dataset at `diabetes.csv` or `data/diabetes.csv` next to `app.py`, "
        "or upload it from the sidebar. The app uses only this file and never generates or substitutes data."
    )
    st.stop()

try:
    df, meta = D.load_dataset(source)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the dataset: {e}")
    st.stop()

st.sidebar.success(f"Loaded {len(df)} rows from {meta['source']}")

st.sidebar.subheader("Experiment settings")
seed = int(st.sidebar.number_input("Random seed", 0, 99999, 42))
cv = int(st.sidebar.slider("Cross-validation folds", 3, 10, 5))
primary = st.sidebar.selectbox("Tune models for", ["roc_auc", "f1", "recall", "precision", "accuracy"], index=0)
dedup = st.sidebar.checkbox("Drop exact duplicate rows before the split", value=True)
thr = float(st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01, help="Default 0.50. Choose from the training-set threshold analysis in section 6, never from the test set."))
st.sidebar.caption("Test split is fixed at 20% (stratified on Outcome).")

section = st.sidebar.radio("Section", SECTIONS)

# --------------------------------------------------------------------------- context
key = S.data_key(df)
ctx = SimpleNamespace(
    df=df, meta=meta, seed=seed, cv=cv, primary=primary, dedup=dedup, thr=thr, data_key=key,
    exp_key=f"{key}|{seed}|{cv}|{primary}|{dedup}",
)
ctx.split = lambda: D.make_split(df, seed, dedup)
ctx.exp = lambda: S.get_experiment(key, df, seed, cv, primary, dedup)

PAGES = {
    SECTIONS[0]: VD.provenance,
    SECTIONS[1]: VD.inspection,
    SECTIONS[2]: VD.preprocessing,
    SECTIONS[3]: VD.eda,
    SECTIONS[4]: VM.modelling,
    SECTIONS[5]: VM.evaluation,
    SECTIONS[6]: VX.explainability,
    SECTIONS[7]: VR.critical,
    SECTIONS[8]: VR.export,
}
PAGES[section](ctx)
