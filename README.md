# Customer Churn Intelligence System

This project provides an end-to-end **Customer Churn Analysis and Prediction System** in Python, including:

- Data loading (local CSV or Telco fallback URL)
- Data cleaning and feature engineering
- EDA with saved visualizations and insights
- Two baseline classifiers (Logistic Regression + Random Forest)
- Model evaluation metrics and plots
- Explainability (Random Forest feature importance + SHAP summary)
- Business insights and actionable churn-reduction recommendations

## Run

```bash
python churn_analysis_system.py
```

## Outputs

Artifacts are saved under `outputs/`:

- EDA plots
- Confusion matrices and ROC curves
- `model_comparison.csv`
- Feature importance and SHAP plot (if `shap` installed)
- `business_report.txt`

## Dataset

The script tries to load:

1. `data/telco_churn.csv` (preferred local file)
2. IBM Telco CSV from GitHub (automatic fallback)

If your environment has no internet access, place your churn dataset at `data/telco_churn.csv`.
