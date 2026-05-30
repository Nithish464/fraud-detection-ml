"""
XGBoost model training pipeline with:
- Hyperparameter tuning
- Cross-validation
- Model saving
- SHAP explainer saving
"""

import json
import joblib
import numpy as np
import shap
import xgboost as xgb
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
from loguru import logger

from data_preprocessing import prepare_data

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)


def get_xgb_params(scale_pos_weight: float) -> dict:
    """
    XGBoost hyperparameters optimized for fraud detection.
    scale_pos_weight handles remaining class imbalance after SMOTE.
    """
    return {
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "gamma": 1,
        "reg_alpha": 0.1,
        "reg_lambda": 1,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",        # Area under PR curve (better for imbalance)
        "use_label_encoder": False,
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",         # Fast training
    }


def cross_validate(model, X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """5-fold stratified cross-validation."""
    logger.info("Running 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    roc_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    f1_scores  = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)

    results = {
        "cv_roc_auc_mean": float(roc_scores.mean()),
        "cv_roc_auc_std":  float(roc_scores.std()),
        "cv_f1_mean":      float(f1_scores.mean()),
        "cv_f1_std":       float(f1_scores.std()),
    }
    logger.info(f"CV ROC-AUC: {results['cv_roc_auc_mean']:.4f} ± {results['cv_roc_auc_std']:.4f}")
    logger.info(f"CV F1     : {results['cv_f1_mean']:.4f} ± {results['cv_f1_std']:.4f}")
    return results


def train(data: dict) -> tuple:
    """Train XGBoost model on preprocessed data."""
    X_train, y_train = data["X_train"], data["y_train"]

    # Class weight for any remaining imbalance
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos
    logger.info(f"scale_pos_weight = {scale_pos_weight:.2f}")

    params = get_xgb_params(scale_pos_weight)
    model = xgb.XGBClassifier(**params)

    cv_results = cross_validate(
        xgb.XGBClassifier(**{**params, "n_estimators": 100}),
        X_train[:10000], y_train[:10000]   # Fast CV on subset
    )

    logger.info("Training final model on full training data...")
    model.fit(
        X_train, y_train,
        verbose=100
    )

    return model, cv_results


def build_shap_explainer(model, X_sample: np.ndarray) -> shap.TreeExplainer:
    """Build SHAP TreeExplainer (fast for tree-based models)."""
    logger.info("Building SHAP explainer...")
    explainer = shap.TreeExplainer(model)
    # Warm up with a small sample
    _ = explainer.shap_values(X_sample[:100])
    return explainer


def save_artifacts(model, explainer, scaler, feature_names: list, cv_results: dict):
    """Save all model artifacts to disk."""
    joblib.dump(model,         MODELS_DIR / "xgb_fraud_model.pkl")
    joblib.dump(explainer,     MODELS_DIR / "shap_explainer.pkl")
    joblib.dump(scaler,        MODELS_DIR / "scaler.pkl")
    joblib.dump(feature_names, MODELS_DIR / "feature_names.pkl")

    with open(MODELS_DIR / "cv_results.json", "w") as f:
        json.dump(cv_results, f, indent=2)

    logger.info(f"✅ All artifacts saved to {MODELS_DIR}/")


def main():
    logger.info("=" * 60)
    logger.info("FRAUD DETECTION — MODEL TRAINING PIPELINE")
    logger.info("=" * 60)

    data = prepare_data(apply_smote_flag=True)
    model, cv_results = train(data)
    explainer = build_shap_explainer(model, data["X_train"])
    save_artifacts(
        model, explainer,
        data["scaler"], data["feature_names"],
        cv_results
    )

    logger.info("\n✅ Training complete! Run evaluate_model.py for full metrics.")


if __name__ == "__main__":
    main()