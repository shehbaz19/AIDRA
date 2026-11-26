from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "src" / "data" / "global_disaster_response_2018_2024.csv"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
PLOT_DIR = ARTIFACT_DIR / "plots"

NUMERIC_FEATURES = [
    "severity_index",
    "casualties",
    "economic_loss_usd",
    "response_time_hours",
    "aid_amount_usd",
    "response_efficiency_score",
    "recovery_days",
    "latitude",
    "longitude",
]
CATEGORICAL_FEATURES = ["country", "disaster_type"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def ensure_dirs() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {
        "date",
        "country",
        "disaster_type",
        "severity_index",
        "casualties",
        "economic_loss_usd",
        "response_time_hours",
        "aid_amount_usd",
        "response_efficiency_score",
        "recovery_days",
        "latitude",
        "longitude",
    }
    missing = expected.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    numeric_cols = [c for c in df.columns if c not in {"date", "country", "disaster_type"}]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=ALL_FEATURES).copy()
    df["year"] = pd.to_datetime(df["date"], errors="coerce").dt.year.fillna(0).astype(int)
    return df


def build_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    # Composite risk score derived from response impact and efficiency.
    def normalize(series: pd.Series) -> pd.Series:
        min_v = series.min()
        max_v = series.max()
        if max_v == min_v:
            return pd.Series(np.zeros(len(series)), index=series.index)
        return (series - min_v) / (max_v - min_v)

    severity = normalize(df["severity_index"])
    casualties = normalize(df["casualties"])
    loss = normalize(df["economic_loss_usd"])
    response_time = normalize(df["response_time_hours"])
    recovery = normalize(df["recovery_days"])
    aid = normalize(df["aid_amount_usd"])
    efficiency = normalize(df["response_efficiency_score"])

    df = df.copy()
    df["risk_score"] = (
        0.28 * severity
        + 0.24 * casualties
        + 0.14 * loss
        + 0.16 * response_time
        + 0.10 * recovery
        - 0.10 * efficiency
        - 0.08 * aid
    ).clip(0, 1)

    threshold = float(df["risk_score"].median())
    df["high_risk"] = (df["risk_score"] >= threshold).astype(int)
    return df, threshold


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def evaluate_model(name: str, pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    y_pred = pipeline.predict(x_test)
    y_proba = pipeline.predict_proba(x_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if y_proba is not None and len(np.unique(y_test)) > 1 else 0.0,
    }
    return metrics


def plot_confusion_matrices(results: Dict[str, Dict[str, float]], models: Dict[str, Pipeline], x_test: pd.DataFrame, y_test: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Confusion Matrices")
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(x_test)
        cm = confusion_matrix(y_test, y_pred)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "confusion_matrices.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(results: Dict[str, Dict[str, float]]) -> None:
    metrics_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    model_names = list(results.keys())
    x = np.arange(len(metrics_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, name in enumerate(model_names):
        values = [results[name][m] for m in metrics_names]
        ax.bar(x + idx * width - width / 2, values, width, label=name)

    ax.set_title("Model Evaluation Comparison")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics_names])
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "model_metrics_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_risk_distribution(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["risk_score"], bins=30, color="#3b82f6", alpha=0.85)
    ax.set_title("Risk Score Distribution")
    ax.set_xlabel("Risk Score")
    ax.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "risk_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_top_disaster_types(df: pd.DataFrame) -> None:
    top = df["disaster_type"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(top.index, top.values, color="#10b981")
    ax.set_title("Top Disaster Types")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(PLOT_DIR / "top_disaster_types.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    df = load_dataset(DATASET_PATH)
    df, threshold = build_target(df)

    x = df[ALL_FEATURES]
    y = df["high_risk"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = make_preprocessor()

    knn_model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", KNeighborsClassifier(n_neighbors=9, weights="distance")),
        ]
    )
    nb_model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", GaussianNB()),
        ]
    )

    knn_model.fit(x_train, y_train)
    nb_model.fit(x_train, y_train)

    models = {"KNN": knn_model, "Naive Bayes": nb_model}
    results = {name: evaluate_model(name, model, x_test, y_test) for name, model in models.items()}

    joblib.dump(knn_model, MODEL_DIR / "knn_risk_model.joblib")
    joblib.dump(nb_model, MODEL_DIR / "naive_bayes_risk_model.joblib")

    plot_confusion_matrices(results, models, x_test, y_test)
    plot_metrics_comparison(results)
    plot_risk_distribution(df)
    plot_top_disaster_types(df)

    summary = {
        "dataset_path": str(DATASET_PATH),
        "rows": int(len(df)),
        "risk_threshold": threshold,
        "features": ALL_FEATURES,
        "class_balance": df["high_risk"].value_counts().sort_index().to_dict(),
        "models": results,
        "artifacts": {
            "models": [str(MODEL_DIR / "knn_risk_model.joblib"), str(MODEL_DIR / "naive_bayes_risk_model.joblib")],
            "plots": [
                str(PLOT_DIR / "confusion_matrices.png"),
                str(PLOT_DIR / "model_metrics_comparison.png"),
                str(PLOT_DIR / "risk_distribution.png"),
                str(PLOT_DIR / "top_disaster_types.png"),
            ],
        },
    }

    with open(ARTIFACT_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
