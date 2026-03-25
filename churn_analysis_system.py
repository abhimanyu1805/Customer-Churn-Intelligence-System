"""
Customer Churn Analysis and Prediction System
============================================
End-to-end workflow for loading Telco-style churn data, preparing it,
performing EDA, training models, evaluating them, and generating
business insights + recommendations.
"""

from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ------------------------------
# Configuration
# ------------------------------
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/"
    "Telco-Customer-Churn.csv"
)
TARGET_COL = "Churn"
OUTPUT_DIR = "outputs"
PLOT_STYLE = "whitegrid"
RANDOM_STATE = 42


@dataclass
class ModelResult:
    """Container for model performance outputs."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


def ensure_output_dir(path: str = OUTPUT_DIR) -> None:
    """Create output directory when it does not exist."""
    os.makedirs(path, exist_ok=True)


def load_dataset(local_path: str = "data/telco_churn.csv", url: str = DATA_URL) -> pd.DataFrame:
    """
    Load dataset from local path first; if missing, download from URL.

    Parameters
    ----------
    local_path : str
        Preferred local CSV path.
    url : str
        Fallback URL for Telco dataset.
    """
    if os.path.exists(local_path):
        print(f"Loading dataset from local file: {local_path}")
        return pd.read_csv(local_path)

    print("Local dataset not found. Downloading Telco-style dataset from URL...")
    return pd.read_csv(url)


# ------------------------------
# Data Cleaning & Feature Engineering
# ------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform core cleaning steps for Telco-style churn data."""
    data = df.copy()

    # Standardize string placeholders that represent missing values.
    data = data.replace(r"^\s*$", np.nan, regex=True)

    # Convert TotalCharges to numeric if present.
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

    # Drop customerID from modeling features if present.
    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    # Normalize target label to 0/1.
    if TARGET_COL in data.columns:
        data[TARGET_COL] = data[TARGET_COL].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})

    return data


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create tenure bands and pricing categories for interpretability."""
    data = df.copy()

    if "tenure" in data.columns:
        tenure_bins = [-1, 12, 24, 48, 72]
        tenure_labels = ["0-12m", "13-24m", "25-48m", "49m+"]
        data["tenure_group"] = pd.cut(data["tenure"], bins=tenure_bins, labels=tenure_labels)

    if "MonthlyCharges" in data.columns:
        # Quantile-based buckets for robust segmentation.
        data["pricing_category"] = pd.qcut(
            data["MonthlyCharges"], q=3, labels=["Low", "Medium", "High"], duplicates="drop"
        )

    return data


# ------------------------------
# EDA + Visualizations
# ------------------------------
def save_plot(fig_name: str) -> str:
    """Persist current matplotlib figure and return path."""
    ensure_output_dir(OUTPUT_DIR)
    path = os.path.join(OUTPUT_DIR, fig_name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved figure: {path}")
    return path


def plot_churn_distribution(df: pd.DataFrame) -> str:
    """Plot churn class distribution."""
    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET_COL, data=df, palette="Set2")
    plt.title("Churn Distribution (0 = No, 1 = Yes)")
    plt.xlabel("Churn")
    plt.ylabel("Customer Count")

    insight = (
        "Insight: This view shows class imbalance (if any). A noticeably smaller churn bar "
        "means retention models should focus on recall for churners."
    )
    print(insight)
    return save_plot("eda_churn_distribution.png")


def plot_churn_vs_tenure(df: pd.DataFrame) -> str:
    """Plot tenure distribution by churn."""
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x="tenure", hue=TARGET_COL, kde=True, bins=30, element="step", stat="density")
    plt.title("Tenure Distribution by Churn")

    insight = (
        "Insight: If churn is concentrated among low-tenure customers, early-lifecycle engagement "
        "is a critical retention lever."
    )
    print(insight)
    return save_plot("eda_churn_vs_tenure.png")


def plot_churn_vs_monthly_charges(df: pd.DataFrame) -> str:
    """Plot monthly charges split by churn."""
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x=TARGET_COL, y="MonthlyCharges", palette="Set3")
    plt.title("Monthly Charges by Churn")

    insight = (
        "Insight: Higher median charges in churned customers can indicate price sensitivity "
        "or weak perceived value at higher price points."
    )
    print(insight)
    return save_plot("eda_churn_vs_monthly_charges.png")


def plot_churn_vs_contract(df: pd.DataFrame) -> str:
    """Plot churn rate by contract type."""
    contract_churn = (
        df.groupby("Contract", observed=False)[TARGET_COL]
        .mean()
        .sort_values(ascending=False)
        .mul(100)
        .reset_index(name="churn_rate_pct")
    )

    plt.figure(figsize=(7, 4))
    sns.barplot(data=contract_churn, x="Contract", y="churn_rate_pct", palette="viridis")
    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Churn Rate (%)")

    insight = (
        "Insight: Month-to-month contracts typically show higher churn than 1-2 year contracts, "
        "highlighting commitment length as a strong churn driver."
    )
    print(insight)
    return save_plot("eda_churn_vs_contract.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Plot heatmap for numeric feature correlations."""
    numeric_df = df.select_dtypes(include=[np.number])

    plt.figure(figsize=(10, 7))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Correlation Heatmap (Numeric Features)")

    insight = (
        "Insight: Correlations help identify redundancy and key relationships (e.g., tenure with "
        "total charges). Strongly correlated predictors may influence model stability."
    )
    print(insight)
    return save_plot("eda_correlation_heatmap.png")


def run_eda(df: pd.DataFrame) -> List[str]:
    """Execute all required EDA views and return file paths."""
    sns.set_style(PLOT_STYLE)
    paths = [
        plot_churn_distribution(df),
        plot_churn_vs_tenure(df),
        plot_churn_vs_monthly_charges(df),
        plot_churn_vs_contract(df),
        plot_correlation_heatmap(df),
    ]
    plt.close("all")
    return paths


# ------------------------------
# Modeling
# ------------------------------
def build_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Create preprocessing pipelines for numeric and categorical columns."""
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )

    return preprocessor, numeric_cols, categorical_cols


def evaluate_model(name: str, y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> ModelResult:
    """Compute classification metrics."""
    return ModelResult(
        name=name,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred),
        recall=recall_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, y_proba),
    )


def plot_confusion(y_true: pd.Series, y_pred: np.ndarray, model_name: str) -> str:
    """Plot confusion matrix for model."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    return save_plot(f"model_confusion_{model_name.lower().replace(' ', '_')}.png")


def plot_roc(y_true: pd.Series, y_proba: np.ndarray, model_name: str) -> str:
    """Plot ROC curve for model."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")

    return save_plot(f"model_roc_{model_name.lower().replace(' ', '_')}.png")


def train_and_evaluate(df: pd.DataFrame) -> Dict[str, object]:
    """Train Logistic Regression and Random Forest, then compare results."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor, _, _ = build_preprocessor(df)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_split=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    metrics: List[ModelResult] = []
    artifacts: Dict[str, Dict[str, object]] = {}

    for model_name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        result = evaluate_model(model_name, y_test, y_pred, y_proba)
        metrics.append(result)

        print(f"\n=== {model_name} ===")
        print(classification_report(y_test, y_pred, digits=3))
        print(
            f"Accuracy={result.accuracy:.3f}, Precision={result.precision:.3f}, "
            f"Recall={result.recall:.3f}, F1={result.f1:.3f}, ROC-AUC={result.roc_auc:.3f}"
        )

        cm_path = plot_confusion(y_test, y_pred, model_name)
        roc_path = plot_roc(y_test, y_proba, model_name)

        artifacts[model_name] = {
            "pipeline": pipe,
            "y_test": y_test,
            "X_test": X_test,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "confusion_plot": cm_path,
            "roc_plot": roc_path,
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
        }

    metrics_df = pd.DataFrame([m.__dict__ for m in metrics]).sort_values(by="f1", ascending=False)
    print("\nModel comparison (sorted by F1):")
    print(metrics_df.to_string(index=False))

    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    return {
        "metrics": metrics_df,
        "artifacts": artifacts,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


# ------------------------------
# Explainability
# ------------------------------
def get_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """Extract expanded feature names after one-hot encoding."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def plot_rf_feature_importance(rf_pipeline: Pipeline, top_n: int = 15) -> str:
    """Plot top feature importances from trained Random Forest."""
    feature_names = get_feature_names(rf_pipeline)
    importances = rf_pipeline.named_steps["model"].feature_importances_

    fi = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(9, 6))
    sns.barplot(data=fi, x="importance", y="feature", palette="magma")
    plt.title(f"Top {top_n} Random Forest Feature Importances")

    return save_plot("explainability_rf_feature_importance.png")


def run_shap_explainability(rf_pipeline: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[str | None, List[Tuple[str, float]]]:
    """Generate SHAP summary plot and return top global SHAP features.

    Returns
    -------
    tuple
        (path_to_plot or None, list of (feature, mean_abs_shap)).
    """
    try:
        import shap  # type: ignore
    except ImportError:
        print("SHAP package not installed. Install with: pip install shap")
        return None, []

    preprocessor = rf_pipeline.named_steps["preprocessor"]
    rf_model = rf_pipeline.named_steps["model"]

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    # Sample for speed and memory efficiency.
    sample_size = min(500, X_test_t.shape[0])
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(np.arange(X_test_t.shape[0]), size=sample_size, replace=False)

    X_sample = X_test_t[sample_idx]

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification, SHAP may return list[class0, class1].
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_sample, feature_names=feature_names, show=False)
    shap_path = save_plot("explainability_shap_summary.png")

    mean_abs = np.abs(sv).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    top_shap = shap_df.sort_values("mean_abs_shap", ascending=False).head(10)

    return shap_path, list(top_shap.itertuples(index=False, name=None))


# ------------------------------
# Business Layer
# ------------------------------
def derive_business_insights(
    df: pd.DataFrame,
    rf_pipeline: Pipeline,
    top_shap_features: List[Tuple[str, float]],
) -> List[str]:
    """Generate concise business insights from model + segmented data."""
    insights: List[str] = []

    fi = pd.DataFrame(
        {
            "feature": get_feature_names(rf_pipeline),
            "importance": rf_pipeline.named_steps["model"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    top_features = fi.head(5)["feature"].tolist()
    insights.append(f"Top Random Forest drivers of churn include: {', '.join(top_features)}.")

    if top_shap_features:
        shap_names = [f for f, _ in top_shap_features[:5]]
        insights.append(f"SHAP confirms global impact from: {', '.join(shap_names)}.")

    if "tenure_group" in df.columns:
        tg = df.groupby("tenure_group", observed=False)[TARGET_COL].mean().sort_values(ascending=False)
        worst_group = tg.index[0]
        insights.append(
            f"Highest churn by tenure segment appears in '{worst_group}' with rate {tg.iloc[0]:.1%}."
        )

    if "pricing_category" in df.columns:
        pg = df.groupby("pricing_category", observed=False)[TARGET_COL].mean().sort_values(ascending=False)
        worst_price = pg.index[0]
        insights.append(
            f"Highest churn by price segment appears in '{worst_price}' monthly charge customers at {pg.iloc[0]:.1%}."
        )

    if "Contract" in df.columns:
        cg = df.groupby("Contract", observed=False)[TARGET_COL].mean().sort_values(ascending=False)
        insights.append(
            f"Contract risk pattern: '{cg.index[0]}' has the highest churn ({cg.iloc[0]:.1%}), "
            f"while '{cg.index[-1]}' has the lowest ({cg.iloc[-1]:.1%})."
        )

    return insights


def recommendations() -> List[str]:
    """Business recommendations mapped to common churn patterns."""
    return [
        "Launch proactive onboarding journeys in the first 90 days (welcome calls, setup nudges, usage coaching).",
        "Offer contract-upgrade incentives for month-to-month customers (discounted annual bundles, loyalty credits).",
        "Deploy value-based pricing actions for high-charge/high-risk users (plan optimization, personalized discounts).",
        "Create a churn early-warning system that triggers retention outreach when churn probability exceeds a threshold.",
        "Bundle high-retention services (e.g., security/support add-ons) for at-risk customers to increase stickiness.",
        "Run win-back campaigns on recently churned profiles that resemble current high-risk active customers.",
    ]


def save_text_report(
    model_metrics: pd.DataFrame,
    insights: List[str],
    recs: List[str],
    shap_path: str | None,
) -> str:
    """Write a concise business report artifact."""
    lines: List[str] = []
    lines.append("CUSTOMER CHURN ANALYSIS REPORT")
    lines.append("=" * 36)
    lines.append("\n1) Model Performance Summary")
    lines.append(model_metrics.to_string(index=False))

    lines.append("\n2) Business Insights")
    for i, item in enumerate(insights, start=1):
        lines.append(f"{i}. {item}")

    lines.append("\n3) Actionable Recommendations")
    for i, rec in enumerate(recs, start=1):
        lines.append(f"{i}. {rec}")

    lines.append("\n4) Explainability Artifacts")
    lines.append("- Random Forest feature importance: outputs/explainability_rf_feature_importance.png")
    lines.append(f"- SHAP summary plot: {shap_path if shap_path else 'Not generated (install shap)'}")

    report = "\n".join(lines)
    report_path = os.path.join(OUTPUT_DIR, "business_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print("\n" + textwrap.indent(report, prefix="  "))
    print(f"\nSaved report: {report_path}")
    return report_path


def main() -> None:
    """Execute end-to-end churn workflow."""
    ensure_output_dir(OUTPUT_DIR)

    # 1) Load data
    raw_df = load_dataset()

    # 2) Clean data
    clean_df = clean_data(raw_df)

    # 3 + 4) Feature engineering before EDA/modeling
    model_df = add_engineered_features(clean_df)

    # Drop rows with missing target (if malformed labels exist)
    model_df = model_df.dropna(subset=[TARGET_COL])
    model_df[TARGET_COL] = model_df[TARGET_COL].astype(int)

    print("\nDataset info after cleaning/engineering:")
    print(model_df.info())
    print("\nMissing values by column:")
    print(model_df.isna().sum().sort_values(ascending=False).head(10))

    # 3) EDA
    print("\nRunning EDA and saving plots...")
    run_eda(model_df)

    # 5 + 6) Model training and evaluation
    print("\nTraining and evaluating models...")
    model_outputs = train_and_evaluate(model_df)
    metrics_df = model_outputs["metrics"]

    best_model_name = metrics_df.iloc[0]["name"]
    print(f"\nBest model by F1-score: {best_model_name}")

    # 7) Explainability (Random Forest)
    rf_pipeline = model_outputs["artifacts"]["Random Forest"]["pipeline"]
    fi_path = plot_rf_feature_importance(rf_pipeline)
    print(f"Saved feature importance plot: {fi_path}")

    shap_path, top_shap_features = run_shap_explainability(
        rf_pipeline,
        model_outputs["X_train"],
        model_outputs["X_test"],
    )
    if shap_path:
        print(f"Saved SHAP summary plot: {shap_path}")

    # 8 + 9) Insights and recommendations
    insights = derive_business_insights(model_df, rf_pipeline, top_shap_features)
    print("\nBusiness Insights:")
    for idx, insight in enumerate(insights, start=1):
        print(f"{idx}. {insight}")

    recs = recommendations()
    print("\nActionable Recommendations:")
    for idx, rec in enumerate(recs, start=1):
        print(f"{idx}. {rec}")

    # 10) Save business report
    save_text_report(metrics_df, insights, recs, shap_path)


if __name__ == "__main__":
    main()
