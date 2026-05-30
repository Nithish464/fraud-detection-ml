"""
Model evaluation pipeline:
- Classification report + confusion matrix
- ROC & Precision-Recall curves
- SHAP global feature importance
- Threshold optimization
"""

import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, f1_score
)
from loguru import logger

from data_preprocessing import prepare_data

MODELS_DIR  = Path(__file__).parent.parent / "models"
REPORTS_DIR = Path(__file__).parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def load_artifacts():
    model         = joblib.load(MODELS_DIR / "xgb_fraud_model.pkl")
    explainer     = joblib.load(MODELS_DIR / "shap_explainer.pkl")
    scaler        = joblib.load(MODELS_DIR / "scaler.pkl")
    feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
    return model, explainer, scaler, feature_names


def find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Find threshold that maximizes F1 score on test set."""
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = [f1_score(y_true, (y_proba >= t).astype(int)) for t in thresholds]
    best_threshold = float(thresholds[np.argmax(f1_scores)])
    logger.info(f"Optimal threshold: {best_threshold:.2f} (F1={max(f1_scores):.4f})")
    return best_threshold


def evaluate(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Compute full evaluation metrics."""
    y_proba = model.predict_proba(X_test)[:, 1]
    threshold = find_optimal_threshold(y_test, y_proba)
    y_pred = (y_proba >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_proba)
    avg_prec = average_precision_score(y_test, y_proba)

    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"], output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "roc_auc":          round(roc_auc, 4),
        "avg_precision":    round(avg_prec, 4),
        "threshold":        round(threshold, 2),
        "fraud_precision":  round(report["Fraud"]["precision"], 4),
        "fraud_recall":     round(report["Fraud"]["recall"], 4),
        "fraud_f1":         round(report["Fraud"]["f1-score"], 4),
        "accuracy":         round(report["accuracy"], 4),
        "confusion_matrix": cm.tolist(),
    }

    logger.info("\n" + "=" * 50)
    logger.info("MODEL EVALUATION RESULTS")
    logger.info("=" * 50)
    for k, v in metrics.items():
        if k != "confusion_matrix":
            logger.info(f"  {k:<20}: {v}")
    logger.info(f"  Confusion Matrix:\n{cm}")

    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics, y_proba, y_pred


def plot_roc_pr_curves(y_test: np.ndarray, y_proba: np.ndarray):
    """Plot and save ROC and Precision-Recall curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Model Performance Curves", fontsize=14, fontweight="bold")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    axes[0].plot(fpr, tpr, color="#2563EB", lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    avg_prec = average_precision_score(y_test, y_proba)
    axes[1].plot(recall, precision, color="#16A34A", lw=2, label=f"AP = {avg_prec:.4f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "performance_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ Curves saved to {REPORTS_DIR}/performance_curves.png")


def plot_shap_summary(explainer, X_test: np.ndarray, feature_names: list):
    """SHAP beeswarm summary plot — global feature importance."""
    logger.info("Computing SHAP values (may take ~1 min)...")
    X_sample = X_test[:500]  # Use 500 samples for speed
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        show=False,
        plot_size=(10, 8)
    )
    plt.title("SHAP Feature Importance (Global)", fontsize=13, pad=10)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ SHAP summary saved to {REPORTS_DIR}/shap_summary.png")


def main():
    logger.info("Loading artifacts and test data...")
    model, explainer, scaler, feature_names = load_artifacts()
    data = prepare_data(apply_smote_flag=False)

    metrics, y_proba, y_pred = evaluate(model, data["X_test"], data["y_test"])
    plot_roc_pr_curves(data["y_test"], y_proba)
    plot_shap_summary(explainer, data["X_test"], feature_names)

    logger.info("\n✅ Evaluation complete! Check reports/ folder for visuals.")


if __name__ == "__main__":
    main()
