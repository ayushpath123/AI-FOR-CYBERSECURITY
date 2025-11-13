import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline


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
            "Ensure the column contains TRUE/FALSE (case-insensitive) values."
        )

    return df


def build_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(
    df: pd.DataFrame, perform_tuning: bool = True
) -> Tuple[Pipeline, Dict, List[Tuple[str, float]], Dict]:
    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    base_pipeline = build_pipeline()
    search_info: Dict = {}

    if perform_tuning:
        param_distributions = {
            "model__n_estimators": [100, 200, 300, 400],
            "model__max_depth": [None, 10, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None],
            "model__bootstrap": [True, False],
        }

        search = RandomizedSearchCV(
            estimator=base_pipeline,
            param_distributions=param_distributions,
            n_iter=20,
            scoring="roc_auc",
            cv=3,
            n_jobs=-1,
            random_state=42,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        search_info = {
            "best_params": search.best_params_,
            "best_cv_score": float(search.best_score_),
        }
    else:
        pipeline = base_pipeline
        pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    confusion = confusion_matrix(y_test, y_pred)
    class_report_text = classification_report(y_test, y_pred)
    class_report_dict = classification_report(y_test, y_pred, output_dict=True)
    class_report_dict = {
        key: (
            {metric: float(value) for metric, value in metrics.items()}
            if isinstance(metrics, dict)
            else float(metrics)
        )
        for key, metrics in class_report_dict.items()
    }

    precision, recall, pr_thresholds = precision_recall_curve(y_test, y_proba)
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
    }

    evaluation = {
        "metrics": metrics,
        "confusion_matrix": confusion.astype(int),
        "classification_report_text": class_report_text,
        "classification_report": class_report_dict,
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        },
        "pr_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": pr_thresholds.tolist(),
        },
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
    }

    feature_importances = pipeline.named_steps["model"].feature_importances_
    feature_ranking = sorted(
        zip(X.columns, feature_importances),
        key=lambda item: item[1],
        reverse=True,
    )

    return pipeline, evaluation, feature_ranking, search_info


def save_artifacts(
    model: Pipeline,
    evaluation: Dict,
    feature_ranking: List[Tuple[str, float]],
    search_info: Dict,
    project_root: Path,
) -> Dict[str, Path]:
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    model_path = project_root / "wangiri_model.pkl"
    joblib.dump(model, model_path)

    metrics_payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "train_size": evaluation["train_size"],
        "test_size": evaluation["test_size"],
        "metrics": evaluation["metrics"],
        "confusion_matrix": evaluation["confusion_matrix"].tolist(),
        "classification_report": evaluation["classification_report"],
        "roc_curve": evaluation["roc_curve"],
        "pr_curve": evaluation["pr_curve"],
        "tuning": search_info,
    }

    metrics_path = artifacts_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, indent=2)

    feature_df = pd.DataFrame(feature_ranking, columns=["feature", "importance"])
    feature_path = artifacts_dir / "feature_importances.csv"
    feature_df.to_csv(feature_path, index=False)

    return {
        "model": model_path,
        "metrics": metrics_path,
        "feature_importances": feature_path,
    }


def print_results(
    evaluation: Dict,
    feature_ranking: List[Tuple[str, float]],
    search_info: Dict,
    artifact_paths: Dict[str, Path],
):
    print("Model Evaluation Metrics")
    print("------------------------")
    print(f"Accuracy: {evaluation['metrics']['accuracy']:.4f}")
    print(f"ROC AUC: {evaluation['metrics']['roc_auc']:.4f}")
    print(f"PR AUC: {evaluation['metrics']['pr_auc']:.4f}")
    print("Confusion Matrix:")
    print(np.array(evaluation["confusion_matrix"]))
    print("Classification Report:")
    print(evaluation["classification_report_text"])

    if search_info:
        print("Best Hyperparameters (RandomizedSearchCV):")
        for param, value in search_info["best_params"].items():
            print(f"  {param}: {value}")
        print(f"Best CV ROC AUC: {search_info['best_cv_score']:.4f}")

    print("Feature Importances (Top 10):")
    for feature, importance in feature_ranking[:10]:
        print(f"{feature}: {importance:.4f}")

    print("\nArtifacts saved:")
    for name, path in artifact_paths.items():
        print(f"  {name}: {path}")


def main():
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "Data" / "wangiri.csv"

    df = load_data(data_path)
    model, evaluation, feature_ranking, search_info = train_model(df)
    artifact_paths = save_artifacts(
        model=model,
        evaluation=evaluation,
        feature_ranking=feature_ranking,
        search_info=search_info,
        project_root=project_root,
    )
    print_results(evaluation, feature_ranking, search_info, artifact_paths)


if __name__ == "__main__":
    main()
