from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "ml_training" / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
SUMMARY_PATH = ROOT / "src" / "data" / "trained_model_summary.json"
DATASET_PATH = ROOT / "src" / "data" / "global_disaster_response_2018_2024.csv"

app = Flask(__name__)
CORS(app)


def _load_summary() -> Dict[str, Any]:
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    fallback = ARTIFACT_DIR / "training_summary.json"
    if fallback.exists():
        with open(fallback, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@lru_cache(maxsize=1)
def _load_dataset_analytics() -> Dict[str, Any]:
    try:
        import pandas as pd

        df = pd.read_csv(DATASET_PATH)
        numeric_cols = [
            "severity_index",
            "casualties",
            "economic_loss_usd",
            "response_time_hours",
            "aid_amount_usd",
            "response_efficiency_score",
            "recovery_days",
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=numeric_cols + ["country", "disaster_type"])

        def normalize(series):
            min_v = float(series.min())
            max_v = float(series.max())
            if max_v == min_v:
                return series * 0
            return (series - min_v) / (max_v - min_v)

        risk = (
            0.28 * normalize(df["severity_index"])
            + 0.24 * normalize(df["casualties"])
            + 0.14 * normalize(df["economic_loss_usd"])
            + 0.16 * normalize(df["response_time_hours"])
            + 0.10 * normalize(df["recovery_days"])
            - 0.10 * normalize(df["response_efficiency_score"])
            - 0.08 * normalize(df["aid_amount_usd"])
        ).clip(0, 1)
        df = df.assign(risk_score=risk)
        low = float(df["risk_score"].quantile(0.33))
        high = float(df["risk_score"].quantile(0.66))
        top_types = df["disaster_type"].value_counts().head(10)
        yearly = df.assign(year=pd.to_datetime(df["date"], errors="coerce").dt.year.fillna(0).astype(int))
        yearly = yearly[yearly["year"] > 0]["year"].value_counts().sort_index()
        risk_buckets = {
            "LOW": int((df["risk_score"] < low).sum()),
            "MEDIUM": int(((df["risk_score"] >= low) & (df["risk_score"] < high)).sum()),
            "HIGH": int((df["risk_score"] >= high).sum()),
        }

        return {
            "rows": int(len(df)),
            "averages": {
                "severityIndex": float(df["severity_index"].mean()),
                "casualties": float(df["casualties"].mean()),
                "responseTimeHours": float(df["response_time_hours"].mean()),
                "aidAmountUsd": float(df["aid_amount_usd"].mean()),
                "responseEfficiencyScore": float(df["response_efficiency_score"].mean()),
                "recoveryDays": float(df["recovery_days"].mean()),
            },
            "topTypes": [{"label": idx, "value": int(val)} for idx, val in top_types.items()],
            "riskBuckets": risk_buckets,
            "yearlySeries": [{"year": int(idx), "value": int(val)} for idx, val in yearly.items()],
            "riskThresholdLow": low,
            "riskThresholdHigh": high,
        }
    except Exception as exc:
        return {"error": str(exc)}


@lru_cache(maxsize=1)
def _load_models() -> Dict[str, Any]:
    knn_path = MODEL_DIR / "knn_risk_model.joblib"
    nb_path = MODEL_DIR / "naive_bayes_risk_model.joblib"
    return {
        "KNN": joblib.load(knn_path) if knn_path.exists() else None,
        "Naive Bayes": joblib.load(nb_path) if nb_path.exists() else None,
    }


def _victim_payload_to_df_row(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "severity_index": payload.get("severity_index", payload.get("severityScore", 1)),
        "casualties": payload.get("casualties", 0),
        "economic_loss_usd": payload.get("economic_loss_usd", 0),
        "response_time_hours": payload.get("response_time_hours", payload.get("timeTrapped", 1)),
        "aid_amount_usd": payload.get("aid_amount_usd", 0),
        "response_efficiency_score": payload.get("response_efficiency_score", payload.get("vitalScore", 1)),
        "recovery_days": payload.get("recovery_days", 0),
        "latitude": payload.get("latitude", 0),
        "longitude": payload.get("longitude", 0),
        "country": payload.get("country", "Unknown"),
        "disaster_type": payload.get("disaster_type", payload.get("disasterType", "Unknown")),
    }


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/summary")
def summary():
    data = _load_summary()
    data.update(_load_dataset_analytics())
    return jsonify(data)


@app.post("/api/predict")
def predict_one():
    payload = request.get_json(force=True, silent=True) or {}
    row = _victim_payload_to_df_row(payload)
    models = _load_models()

    try:
        import pandas as pd

        x = pd.DataFrame([row])
        result = {}
        for name, model in models.items():
            if model is None:
                continue
            probability = float(model.predict_proba(x)[0][1])
            result[name] = {
                "probability": probability,
                "prediction": "WILL SURVIVE" if probability >= 0.5 else "CRITICAL RISK",
            }
        return jsonify({"victim": payload, "predictions": result})
    except Exception as exc:
        return jsonify({"error": str(exc), "predictions": {}}), 500


@app.post("/api/predict-batch")
def predict_batch():
    payload = request.get_json(force=True, silent=True) or {}
    victims: List[Dict[str, Any]] = payload.get("victims", [])
    models = _load_models()

    try:
        import pandas as pd

        rows = [_victim_payload_to_df_row(v) for v in victims]
        x = pd.DataFrame(rows)
        output = []
        for idx, victim in enumerate(victims):
            per_victim = {"id": victim.get("id"), "name": victim.get("name"), "predictions": {}}
            for name, model in models.items():
                if model is None:
                    continue
                probability = float(model.predict_proba(x.iloc[[idx]])[0][1])
                per_victim["predictions"][name] = {
                    "probability": probability,
                    "prediction": "WILL SURVIVE" if probability >= 0.5 else "CRITICAL RISK",
                }
            output.append(per_victim)
        return jsonify({"victims": output})
    except Exception as exc:
        return jsonify({"error": str(exc), "victims": []}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
