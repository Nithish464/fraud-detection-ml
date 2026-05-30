"""
ML inference logic — loads model once at startup, reuses for all requests.
"""

import time
import json
import numpy as np
import shap
from pathlib import Path
from loguru import logger

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from utils import load_model_artifacts, preprocess_single

MODELS_DIR  = Path(__file__).parent.parent / "models"
REPORTS_DIR = Path(__file__).parent.parent / "reports"

THRESHOLD = 0.35   # Default; overridden by metrics.json if available


def _load_threshold() -> float:
    metrics_path = REPORTS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f).get("threshold", THRESHOLD)
    return THRESHOLD


def _risk_level(prob: float) -> str:
    if prob < 0.3:  return "LOW"
    if prob < 0.5:  return "MEDIUM"
    if prob < 0.75: return "HIGH"
    return "CRITICAL"


class FraudPredictor:
    """Singleton predictor that holds model in memory."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        if self._loaded:
            return
        logger.info("Loading model artifacts into memory...")
        self.model, self.explainer, self.scaler, self.feature_names = load_model_artifacts()
        self.threshold = _load_threshold()
        self._loaded = True
        logger.info(f"✅ Model ready | threshold={self.threshold}")

    def predict(self, transaction: dict) -> dict:
        t0 = time.perf_counter()
        X = preprocess_single(transaction, self.scaler, self.feature_names)
        prob = float(self.model.predict_proba(X)[0, 1])
        is_fraud = prob >= self.threshold
        elapsed = (time.perf_counter() - t0) * 1000

        return {
            "is_fraud": is_fraud,
            "fraud_probability": round(prob, 4),
            "risk_level": _risk_level(prob),
            "inference_time_ms": round(elapsed, 2),
        }

    def predict_batch(self, transactions: list[dict]) -> list[dict]:
        return [self.predict(t) for t in transactions]

    def explain(self, transaction: dict) -> dict:
        t0 = time.perf_counter()
        X = preprocess_single(transaction, self.scaler, self.feature_names)
        prob = float(self.model.predict_proba(X)[0, 1])

        shap_values = self.explainer.shap_values(X)[0]
        top_idx = np.argsort(np.abs(shap_values))[::-1][:10]

        top_features = []
        for i in top_idx:
            val = float(shap_values[i])
            top_features.append({
                "feature":    self.feature_names[i],
                "shap_value": round(val, 4),
                "direction":  "increases fraud risk" if val > 0 else "decreases fraud risk",
            })

        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "is_fraud":           prob >= self.threshold,
            "fraud_probability":  round(prob, 4),
            "top_features":       top_features,
            "inference_time_ms":  round(elapsed, 2),
        }


predictor = FraudPredictor()
