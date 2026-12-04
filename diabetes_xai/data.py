"""Data loading, validation, inspection and leakage-safe splitting.

Only the user-supplied diabetes.csv is ever used. Nothing in this module
generates, simulates or embeds data.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"
# Columns where a recorded value of 0 is physiologically impossible.
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

FEATURE_INFO = {
    "Pregnancies": "Number of times pregnant",
    "Glucose": "Plasma glucose concentration",
    "BloodPressure": "Diastolic blood pressure (mm Hg)",
    "SkinThickness": "Triceps skin fold thickness (mm)",
    "Insulin": "2-hour serum insulin (mu U/ml)",
    "BMI": "Body mass index (kg/m^2)",
    "DiabetesPedigreeFunction": "Hereditary influence score",
    "Age": "Age (years)",
}

# Analyst-defined screening ranges used only to FLAG suspicious values
# (they are not used to delete or alter any record).
PLAUSIBLE = {
    "Pregnancies": (0, 20),
    "Glucose": (40, 400),
    "BloodPressure": (30, 140),
    "SkinThickness": (3, 100),
    "Insulin": (1, 1000),
    "BMI": (12, 70),
    "DiabetesPedigreeFunction": (0.0, 3.0),
    "Age": (18, 100),
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- loading
def candidate_paths() -> list[Path]:
    paths: list[Path] = []
    env = os.environ.get("DIABETES_CSV")
    if env:
        paths.append(Path(env))
    paths += [
        PROJECT_ROOT / "diabetes.csv",
        PROJECT_ROOT / "data" / "diabetes.csv",
        Path.cwd() / "diabetes.csv",
        Path.cwd() / "data" / "diabetes.csv",
    ]
    return paths


def locate_dataset() -> Path | None:
    for p in candidate_paths():
        if p.is_file():
            return p
    return None


def load_dataset(source) -> tuple[pd.DataFrame, dict]:
    """Load and validate the CSV. `source` is a path or a file-like object."""
    raw = pd.read_csv(source)
    raw.columns = [str(c).strip() for c in raw.columns]
    lookup = {c.lower(): c for c in raw.columns}
    rename, missing = {}, []
    for need in FEATURES + [TARGET]:
        if need.lower() in lookup:
            rename[lookup[need.lower()]] = need
        else:
            missing.append(need)
    if missing:
        raise ValueError(
            f"The file is missing required column(s): {', '.join(missing)}. "
            f"Found: {', '.join(raw.columns)}"
        )
    extra = [c for c in raw.columns if c not in rename]
    df = raw.rename(columns=rename)[FEATURES + [TARGET]].copy()
    na_before = int(df.isna().sum().sum())
    df = df.apply(pd.to_numeric, errors="coerce")
    coerced = int(df.isna().sum().sum()) - na_before
    if df[TARGET].isna().any():
        raise ValueError("Outcome contains missing or non-numeric values.")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Outcome must be coded 0 = non-diabetic, 1 = diabetic.")
    df[TARGET] = df[TARGET].astype(int)
    meta = {
        "source": str(source) if isinstance(source, (str, Path)) else getattr(source, "name", "uploaded file"),
        "all_columns": list(raw.columns),
        "extra_columns": extra,
        "non_numeric_coerced_to_nan": coerced,
        "raw_dtypes": {c: str(t) for c, t in raw.dtypes.items()},
    }
    return df, meta


# --------------------------------------------------------------------------- inspection
def overview(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "predictors": len(FEATURES),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def dtype_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        rows.append(
            {
                "Variable": c,
                "Role": "Target" if c == TARGET else "Predictor",
                "Type": str(df[c].dtype),
                "Meaning": FEATURE_INFO.get(c, "Diabetes status (0 = non-diabetic, 1 = diabetic)"),
                "Unique values": int(df[c].nunique()),
                "Min": df[c].min(),
                "Max": df[c].max(),
            }
        )
    return pd.DataFrame(rows)


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    n = df.isna().sum()
    return pd.DataFrame({"Missing (NaN)": n, "Missing %": (100 * n / len(df)).round(2)})


def duplicate_info(df: pd.DataFrame) -> dict:
    feats_dup = df.duplicated(subset=FEATURES, keep=False)
    conflicting = 0
    if feats_dup.any():
        g = df[feats_dup].groupby(FEATURES)[TARGET].nunique()
        conflicting = int((g > 1).sum())
    return {
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "rows_sharing_identical_predictors": int(feats_dup.sum()),
        "predictor_groups_with_conflicting_outcome": conflicting,
    }


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    vc = df[TARGET].value_counts().sort_index()
    out = pd.DataFrame({"Class": ["0 = Non-diabetic", "1 = Diabetic"], "Count": vc.values})
    out["Percent"] = (100 * out["Count"] / out["Count"].sum()).round(2)
    return out


def zero_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in FEATURES:
        z = df[c] == 0
        row = {
            "Variable": c,
            "Zeros": int(z.sum()),
            "Zeros %": round(100 * z.mean(), 2),
            "Zero is physiologically valid?": "Yes" if c not in ZERO_INVALID else "No",
            "Diabetic rate when 0": round(df.loc[z, TARGET].mean(), 3) if z.any() else np.nan,
            "Diabetic rate when > 0": round(df.loc[~z, TARGET].mean(), 3) if (~z).any() else np.nan,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def rows_with_any_invalid_zero(df: pd.DataFrame) -> dict:
    mask = (df[ZERO_INVALID] == 0)
    return {
        "rows_with_at_least_one_invalid_zero": int(mask.any(axis=1).sum()),
        "rows_with_two_or_more": int((mask.sum(axis=1) >= 2).sum()),
        "rows_with_three_or_more": int((mask.sum(axis=1) >= 3).sum()),
    }


def plausibility_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in FEATURES:
        s = df[c]
        lo, hi = PLAUSIBLE[c]
        zeros = int((s == 0).sum()) if c in ZERO_INVALID else 0
        core = s[s != 0] if c in ZERO_INVALID else s
        core = core.dropna()
        q1, q3 = core.quantile(0.25), core.quantile(0.75)
        iqr = q3 - q1
        rows.append(
            {
                "Variable": c,
                "Screening range": f"{lo} to {hi}",
                "Negative values": int((s < 0).sum()),
                "Invalid zeros": zeros,
                "Below range (excl. zeros)": int((core < lo).sum()),
                "Above range": int((core > hi).sum()),
                "Tukey outliers (1.5 IQR, excl. zeros)": int(((core < q1 - 1.5 * iqr) | (core > q3 + 1.5 * iqr)).sum()),
                "Observed min": s.min(),
                "Observed max": s.max(),
                "Non-integer count values": int((s.dropna() % 1 != 0).sum()) if c in ("Pregnancies", "Age") else 0,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- provenance / anonymisation
def k_anonymity(df: pd.DataFrame, qi: list[str]) -> dict:
    sizes = df.groupby(qi).size()
    per_row = df.groupby(qi)[TARGET].transform("size")
    return {
        "Quasi-identifiers": ", ".join(qi),
        "Equivalence classes": int(len(sizes)),
        "Smallest class (k)": int(sizes.min()),
        "Records in classes with k < 5 (%)": round(100 * float((per_row < 5).mean()), 1),
        "Records unique on these fields": int((per_row == 1).sum()),
    }


def anonymisation_checks(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    id_pattern = re.compile(r"(^id$|_id$|^id_|name|surname|dob|birth|address|phone|email|ssn|nhs|mrn|postcode|zip)", re.I)
    suspicious = [c for c in meta["all_columns"] if id_pattern.search(c)]
    object_cols = [c for c, t in meta["raw_dtypes"].items() if t in ("object", "str", "string")]
    rows = [
        ("No direct-identifier column names (name, ID, DOB, address, phone, e-mail, NHS/SSN...)",
         "PASS" if not suspicious else "FAIL", ", ".join(suspicious) or "none found"),
        ("No free-text / string columns that could hold identifying text",
         "PASS" if not object_cols else "CHECK", ", ".join(object_cols) or "all columns numeric"),
        ("No unexpected extra columns beyond the 9 documented attributes",
         "PASS" if not meta["extra_columns"] else "CHECK", ", ".join(meta["extra_columns"]) or "none"),
        ("No exact dates or geographic fields",
         "PASS" if not any(re.search(r"date|lat|lon|city|country|region", c, re.I) for c in meta["all_columns"]) else "CHECK",
         "column-name screen only"),
    ]
    k1 = k_anonymity(df, ["Age", "Pregnancies"])
    k2 = k_anonymity(df, ["Age", "Pregnancies", "BMI"])
    rows.append(("Re-identification risk on Age + Pregnancies (k-anonymity)",
                 "PASS" if k1["Smallest class (k)"] >= 2 else "CHECK",
                 f"smallest class k={k1['Smallest class (k)']}; {k1['Records in classes with k < 5 (%)']}% of records in classes with k<5"))
    rows.append(("Re-identification risk on Age + Pregnancies + BMI (k-anonymity)",
                 "PASS" if k2["Smallest class (k)"] >= 2 else "CHECK",
                 f"{k2['Records unique on these fields']} records unique on these fields (informational; an adversary would still need an external linked dataset)"))
    return pd.DataFrame(rows, columns=["Check", "Result", "Evidence"])


def lineage_check(df: pd.DataFrame) -> dict:
    """Detect whether the data matches the widely circulated Pima Indians Diabetes Database."""
    cols_match = True  # validated by load_dataset
    shape_match = len(df) == 768
    positives_match = int(df[TARGET].sum()) == 268
    return {
        "schema_matches_pima": cols_match,
        "shape_matches_pima": shape_match,
        "class_counts_match_pima": positives_match,
        "likely_pima_derived": cols_match and shape_match and positives_match,
    }


# --------------------------------------------------------------------------- splitting / zero handling
def zeros_to_nan(X: pd.DataFrame) -> pd.DataFrame:
    """Rule-based (not data-fitted) recoding: 0 in the five invalid-zero columns -> NaN."""
    X = X.copy()
    for c in ZERO_INVALID:
        X[c] = X[c].replace(0, np.nan)
    return X


def make_split(df: pd.DataFrame, seed: int, drop_duplicates: bool = True, test_size: float = 0.20):
    """80:20 stratified split on Outcome, performed BEFORE any fitted preprocessing."""
    d = df.drop_duplicates().reset_index(drop=True) if drop_duplicates else df.reset_index(drop=True)
    X, y = d[FEATURES], d[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
