"""Shared utility functions."""

import time
import joblib
import numpy as np
from pathlib import Path
from loguru import logger

MODELS_DIR = Path(__file__).parent.parent / "models"


def load_model_artifacts():
    """Load all saved model artifacts."""
    model         = joblib.load(MODELS_DIR / "xgb_fraud_model.pkl")
    explainer     = joblib.load(MODELS_DIR / "shap_explainer.pkl")
    scaler        = joblib.load(MODELS_DIR / "scaler.pkl")
    feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
    return model, explainer, scaler, feature_names


def preprocess_single(transaction: dict, scaler, feature_names: list) -> np.ndarray:
    """Preprocess a single transaction dict into model-ready array."""
    import pandas as pd
    df = pd.DataFrame([transaction])

    # Replicate feature engineering from training
    if "Time" in df.columns and "Amount" in df.columns:
        df["Hour"]      = (df["Time"] / 3600).astype(int) % 24
        df["IsNight"]   = ((df["Hour"] >= 22) | (df["Hour"] <= 5)).astype(int)
        df["LogAmount"] = np.log1p(df["Amount"])
        df["AmountBin"] = pd.cut(
            df["Amount"],
            bins=[0, 10, 50, 200, 1000, 10000],
            labels=[0, 1, 2, 3, 4]
        ).astype(int)
        df = df.drop(columns=["Time", "Amount"])

    df = df.reindex(columns=feature_names, fill_value=0)
    return scaler.transform(df)


def timed(fn):
    """Decorator to log function execution time."""
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"{fn.__name__} took {elapsed_ms:.1f}ms")
        return result
    return wrapper
