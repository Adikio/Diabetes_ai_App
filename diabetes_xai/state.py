"""Cached computations (Streamlit caches keep every heavy step to a single run)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from . import evaluation as ev
from . import explain as xp
from . import models
from .data import make_split


def data_key(df: pd.DataFrame) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:12]


@st.cache_resource(show_spinner="Stratified 80:20 split, then cross-validated tuning of both models on the training set (about a minute)...")
def get_experiment(key: str, _df, seed: int, cv_folds: int, primary: str, dedup: bool):
    return models.run_experiment(_df, seed, cv_folds, primary, dedup)


@st.cache_data(show_spinner="Running the zero-handling sensitivity analysis (training-set cross-validation)...")
def get_zero_sensitivity(key: str, _df, seed: int, cv_folds: int, dedup: bool):
    Xtr, _, ytr, _ = make_split(_df, seed, dedup)
    return models.zero_sensitivity(Xtr, ytr, seed, cv_folds)


@st.cache_data(show_spinner="Bootstrapping test-set metrics (1,000 paired resamples)...")
def get_bootstrap(exp_key: str, _exp, thr: float, n_boot: int):
    return ev.bootstrap_comparison(_exp, thr, n_boot)


@st.cache_data(show_spinner="Computing out-of-fold predictions on the training set...")
def get_oof(exp_key: str, _exp, name: str):
    return ev.oof_probabilities(_exp, name)


@st.cache_data(show_spinner="Computing permutation importance on the training data...")
def get_rf_importance(exp_key: str, _exp):
    return models.rf_importances(_exp)


@st.cache_resource(show_spinner="Computing SHAP values for the whole test set...")
def get_shap(exp_key: str, _exp, name: str):
    b = xp.make_bundle(_exp, name)
    Xtr = xp.impute(b, _exp.Xn_train)
    Xte = xp.impute(b, _exp.Xn_test)
    sv, base, units = xp.compute_shap(b, Xtr, Xte)
    err = xp.shap_additivity_error(b, Xte, sv, base)
    return {"bundle": b, "Xtr": Xtr, "Xte": Xte, "sv": sv, "base": base, "units": units, "add_err": err}


@st.cache_data(show_spinner="Running LIME on the selected records...")
def get_lime_cases(exp_key: str, _exp, name: str, positions: tuple, seed: int, num_samples: int):
    s = get_shap(exp_key, _exp, name)
    return xp.lime_matrix(s["bundle"], s["Xtr"], s["Xte"].values[list(positions)], seed, num_samples)


@st.cache_data(show_spinner="Running LIME on a random sample of test records...")
def get_lime_global(exp_key: str, _exp, name: str, n_records: int, seed: int, num_samples: int):
    s = get_shap(exp_key, _exp, name)
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(len(s["Xte"]), size=min(n_records, len(s["Xte"])), replace=False))
    W, R2 = xp.lime_matrix(s["bundle"], s["Xtr"], s["Xte"].values[pos], seed, num_samples)
    return pos, W, R2


@st.cache_data(show_spinner="Repeating LIME with different random seeds...")
def get_lime_stability(exp_key: str, _exp, name: str, position: int, n_seeds: int, num_samples: int, base_seed: int, k: int):
    s = get_shap(exp_key, _exp, name)
    seeds = [base_seed + 1000 * i for i in range(n_seeds)]
    return xp.lime_stability(s["bundle"], s["Xtr"], s["Xte"].values[position], seeds, num_samples, k)
