# Diabetes prediction with explainable AI (Streamlit)

Logistic Regression (interpretable baseline) vs Random Forest (flexible model) on the supplied `diabetes.csv`,
explained with SHAP and LIME. **Only your dataset is used.** The app never generates, simulates or embeds data; if the file is missing it stops with an error.

> Research and teaching prototype. Not clinical validation; does not replace clinical judgement.

## Run

```bash
pip install -r requirements.txt
# put your dataset at  ./diabetes.csv  or  ./data/diabetes.csv   (or upload it in the sidebar)
streamlit run app.py
```

Expected columns: `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome` (0/1).
Optionally set `DIABETES_CSV=/path/to/diabetes.csv`.

## Sections and the requirements they cover

| Section | Requirement |
|---|---|
| 1 Provenance and anonymisation | Provenance, licence, anonymisation status (data-driven screen + fields to record the Mendeley details) |
| 2 Data inspection | Size, types, missing values, duplicates, class balance, unlikely values; zeros in Glucose / BloodPressure / SkinThickness / Insulin / BMI with documented, justified treatment and a sensitivity analysis |
| 3 Preparation pipeline | Split first; imputation and scaling fitted on training data only; scaling for LR only; visible proof of no leakage |
| 4 EDA | pandas / NumPy / Matplotlib / Seaborn: descriptive stats, histograms, boxplots, correlation, class-distribution chart, collinearity (pairs and VIF) |
| 5 Models and tuning | LR and RF, stratified 80:20 split, CV and grid search on training only, automated leakage audit (PASS/FAIL) |
| 6 Evaluation | Precision, recall, F1, ROC-AUC, confusion matrices, accuracy (not alone), same test data for both, bootstrap CIs, McNemar, FP/FN analysis, subgroup check, training-only threshold analysis |
| 7 Explainability | SHAP global summary + local; LIME local for the same TP/TN/FP/FN records; SHAP-vs-LIME comparison (top features, direction, consistency); LIME multi-seed stability test |
| 8 Critical analysis | RF gain vs complexity, whether SHAP/LIME make RF understandable, bias and limitations, non-causal explanations, not-clinical-validation statements |
| 9 Export | Metrics, predictions, SHAP values (CSV) and a Markdown run summary |

## Notes

- The first visit to section 5 trains both models (grid search); results are cached for the session.
- Fixed design choices: 20% stratified test split, median imputation after recoding impossible zeros to NaN, L2 Logistic Regression.
- Change the seed, CV folds, tuning metric, duplicate handling and decision threshold in the sidebar.
