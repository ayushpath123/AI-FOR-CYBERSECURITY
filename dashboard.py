import json
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


@st.cache_data(show_spinner=False)
def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    if "Phone Number" in df.columns:
        df = df.drop(columns=["Phone Number"])
    if "Churn" not in df.columns:
        raise KeyError("Expected 'Churn' column in dataset.")

    df["Churn"] = (
        df["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0})
    )

    if df["Churn"].isna().any():
        raise ValueError(
            "Unable to convert all 'Churn' values to numeric 0/1. "
            "Ensure the column contains TRUE/FALSE values."
        )

    return df


@st.cache_resource(show_spinner=False)
def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run `python train.py` first."
        )
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def evaluate_model(_model, df: pd.DataFrame) -> Dict:
    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred = _model.predict(X_test)
    y_proba = _model.predict_proba(X_test)[:, 1]

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_dict = {
        label: (
            {metric: float(value) for metric, value in metrics.items()}
            if isinstance(metrics, dict)
            else float(metrics)
        )
        for label, metrics in report_dict.items()
    }

    report_text = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    roc_auc = float(roc_auc_score(y_test, y_proba))
    accuracy = float(accuracy_score(y_test, y_pred))
    precision, recall, pr_thresholds = precision_recall_curve(y_test, y_proba)
    pr_auc = float(average_precision_score(y_test, y_proba))
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)

    return {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "report_dict": report_dict,
        "report_text": report_text,
        "matrix": matrix,
        "precision": precision,
        "recall": recall,
        "pr_thresholds": pr_thresholds,
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
    }


def format_classification_report(report_dict: Dict) -> pd.DataFrame:
    frame_source = {k: v for k, v in report_dict.items() if isinstance(v, dict)}
    report_df = pd.DataFrame(frame_source).transpose()
    if "support" not in report_df.columns:
        report_df["support"] = np.nan
    rename_map = {
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1-Score",
        "support": "Support",
    }
    report_df = report_df.rename(columns=rename_map)
    ordered_cols = ["Precision", "Recall", "F1-Score", "Support"]
    report_df = report_df[ordered_cols]
    accuracy = report_dict.get("accuracy")
    if accuracy is not None:
        support_total = report_dict.get("macro avg", {}).get("support", np.nan)
        report_df.loc["accuracy"] = [np.nan, np.nan, float(accuracy), support_total]
    return report_df


def render_confusion_matrix(cm: np.ndarray):
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            colorscale="Blues",
            showscale=True,
            text=cm,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc_score: float):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC Curve (AUC={auc_score:.3f})")
    )
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
    fig.update_layout(
        title="Receiver Operating Characteristic (ROC)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain="domain"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_pr_curve(recall: np.ndarray, precision: np.ndarray, auc_score: float, baseline: float):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"Precision-Recall (AUC={auc_score:.3f})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[baseline, baseline],
            mode="lines",
            name=f"Baseline (rate={baseline:.2%})",
            line=dict(dash="dash"),
        )
    )
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        yaxis=dict(range=[0, 1]),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_feature_importances(model, feature_names):
    importances = model.named_steps["model"].feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    top_features = feature_names[sorted_idx]
    top_importances = importances[sorted_idx]

    fig = go.Figure(
        data=go.Bar(
            x=top_importances,
            y=top_features,
            orientation="h",
        )
    )
    fig.update_layout(
        title="Feature Importances",
        xaxis_title="Importance",
        yaxis_title="Feature",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["Churn"], errors="ignore")
    corr = numeric_df.corr()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Correlation"),
        )
    )
    fig.update_layout(
        title="Feature Correlation Heatmap",
        xaxis_title="Feature",
        yaxis_title="Feature",
    )
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data(show_spinner=False)
def load_metrics_artifact(metrics_path: Path) -> Optional[Dict]:
    if not metrics_path.exists():
        return None
    with metrics_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data(show_spinner=False)
def load_feature_importances_artifact(feature_path: Path) -> Optional[pd.DataFrame]:
    if not feature_path.exists():
        return None
    return pd.read_csv(feature_path)


def prediction_form(feature_names, df: pd.DataFrame):
    st.sidebar.header("Manual Prediction")
    st.sidebar.caption("Adjust feature values to simulate a customer profile.")

    defaults = df[feature_names].median()
    user_input = {}
    for feature in feature_names:
        min_val = float(df[feature].min())
        max_val = float(df[feature].max())
        default = float(defaults[feature])
        user_input[feature] = st.sidebar.slider(
            feature,
            min_value=min_val,
            max_value=max_val,
            value=default,
            step=(max_val - min_val) / 100 if max_val != min_val else 1.0,
        )

    return pd.DataFrame([user_input])


def main():
    st.set_page_config(page_title="Wangiri Fraud Detection Dashboard", layout="wide")
    st.title("📞 Wangiri Fraud Detection Dashboard")
    st.markdown(
        "Monitor the performance of the Wangiri fraud detection model and explore predictions."
    )

    project_root = Path(__file__).resolve().parent
    data_path = project_root / "Data" / "wangiri.csv"
    model_path = project_root / "wangiri_model.pkl"
    artifacts_dir = project_root / "artifacts"
    metrics_path = artifacts_dir / "metrics.json"
    feature_path = artifacts_dir / "feature_importances.csv"

    try:
        df = load_data(data_path)
        model = load_model(model_path)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    metrics_artifact = load_metrics_artifact(metrics_path)
    feature_artifact = load_feature_importances_artifact(feature_path)

    feature_names = df.drop(columns=["Churn"]).columns
    churn_rate = df["Churn"].mean()
    evaluation = evaluate_model(model, df)
    report_df = format_classification_report(evaluation["report_dict"])

    st.subheader("Dataset Overview")
    st.dataframe(df.head())

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Churn Rate", f"{churn_rate:.2%}")
    with col3:
        st.metric("Features", len(feature_names))
    with col4:
        st.metric("Model Type", "Random Forest")

    eval_tab, feature_tab, data_tab = st.tabs(
        ["Model Evaluation", "Feature Insights", "Data Explorer"]
    )

    with eval_tab:
        metric_cols = st.columns(3)
        metric_cols[0].metric("Accuracy", f"{evaluation['accuracy']:.3f}")
        metric_cols[1].metric("ROC AUC", f"{evaluation['roc_auc']:.3f}")
        metric_cols[2].metric("PR AUC", f"{evaluation['pr_auc']:.3f}")

        st.dataframe(
            report_df.style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}", "Support": "{:.0f}"}
            )
        )

        chart_col1, chart_col2, chart_col3 = st.columns(3)
        with chart_col1:
            render_confusion_matrix(evaluation["matrix"])
        with chart_col2:
            render_roc_curve(evaluation["fpr"], evaluation["tpr"], evaluation["roc_auc"])
        with chart_col3:
            render_pr_curve(
                evaluation["recall"],
                evaluation["precision"],
                evaluation["pr_auc"],
                churn_rate,
            )

        if metrics_artifact:
            with st.expander("Training Run Details", expanded=False):
                st.markdown("**Artifacts**")
                st.write(
                    f"- Metrics JSON: `{metrics_path}`\n"
                    f"- Feature Importances CSV: `{feature_path}`"
                )
                tuning_info = metrics_artifact.get("tuning") or {}
                if tuning_info.get("best_params"):
                    st.markdown("**Best Hyperparameters**")
                    st.json(tuning_info["best_params"])
                    if tuning_info.get("best_cv_score") is not None:
                        st.write(f"Best CV ROC AUC: {tuning_info['best_cv_score']:.4f}")
                st.download_button(
                    "Download metrics.json",
                    data=json.dumps(metrics_artifact, indent=2),
                    file_name="metrics.json",
                    mime="application/json",
                )

    with feature_tab:
        render_feature_importances(model, feature_names.to_numpy())

        if feature_artifact is not None:
            st.write("Top Features from Training Artifact")
            st.dataframe(
                feature_artifact.sort_values("importance", ascending=False).head(15).reset_index(drop=True)
            )
            st.download_button(
                "Download feature_importances.csv",
                data=feature_artifact.to_csv(index=False),
                file_name="feature_importances.csv",
                mime="text/csv",
            )
        else:
            feature_df = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": model.named_steps["model"].feature_importances_,
                }
            ).sort_values("importance", ascending=False)
            st.dataframe(feature_df.head(15).reset_index(drop=True))

    with data_tab:
        render_correlation_heatmap(df)
        with st.expander("Descriptive Statistics", expanded=False):
            st.dataframe(df.describe().transpose())

        st.write("Sample Predictions")
        num_samples = st.slider("Number of random samples to score", 1, 20, 5, key="samples_slider")
        sample_df = df.drop(columns=["Churn"]).sample(num_samples, random_state=42)
        sample_probs = model.predict_proba(sample_df)[:, 1]
        sample_preds = model.predict(sample_df)
        results = sample_df.copy()
        results["Predicted Prob"] = sample_probs
        results["Predicted Churn"] = sample_preds
        st.dataframe(results.sort_values("Predicted Prob", ascending=False).reset_index(drop=True))

    manual_input_df = prediction_form(feature_names, df)
    if st.sidebar.button("Predict Churn Probability"):
        proba = model.predict_proba(manual_input_df)[0, 1]
        pred = model.predict(manual_input_df)[0]
        st.sidebar.success(
            f"Predicted Churn Probability: {proba:.2%} | Prediction: {'Churn' if pred == 1 else 'No Churn'}"
        )

    st.caption(
        "Tip: Rerun `python train.py` after updating the dataset to refresh the model."
    )


if __name__ == "__main__":
    main()

