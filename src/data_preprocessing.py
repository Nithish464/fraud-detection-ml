"""
Data preprocessing pipeline:
- Load and clean raw credit card data
- Feature engineering (time/amount transformations)
- Train/test split
- SMOTE oversampling for class imbalance
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from loguru import logger


DATA_PATH = Path(__file__).parent.parent / "data" / "creditcard.csv"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw dataset with basic validation."""
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows | Fraud rate: {df['Class'].mean()*100:.3f}%")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features from Time and Amount."""
    df = df.copy()

    # Time-based features
    df["Hour"] = (df["Time"] / 3600).astype(int) % 24
    df["IsNight"] = ((df["Hour"] >= 22) | (df["Hour"] <= 5)).astype(int)

    # Amount-based features
    df["LogAmount"] = np.log1p(df["Amount"])
    df["AmountBin"] = pd.cut(
        df["Amount"],
        bins=[0, 10, 50, 200, 1000, 10000],
        labels=[0, 1, 2, 3, 4]
    ).astype(float).fillna(0).astype(int)

    # Drop original Time and Amount (we use scaled versions)
    df = df.drop(columns=["Time", "Amount"])
    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply RobustScaler to numeric columns (robust to outliers)."""
    scaler = RobustScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns
    )
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE to handle class imbalance.
    Creates synthetic fraud examples to balance training data.
    """
    logger.info(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    smote = SMOTE(
        sampling_strategy=0.1,  # Fraud = 10% of training data
        random_state=random_state,
        k_neighbors=5
    )
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    fraud_count = int(y_resampled.sum())
    logger.info(f"After SMOTE: Total={len(y_resampled):,} | Fraud={fraud_count:,}")
    return X_resampled, y_resampled


def prepare_data(
    test_size: float = 0.2,
    apply_smote_flag: bool = True,
    random_state: int = 42
) -> dict:
    """
    Full preprocessing pipeline.

    Returns:
        dict with keys: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = load_data()
    df = engineer_features(df)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Stratified split to maintain fraud ratio in test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    if apply_smote_flag:
        X_train_final, y_train_final = apply_smote(X_train_scaled, y_train)
    else:
        X_train_final = X_train_scaled.values
        y_train_final = y_train.values

    return {
        "X_train": X_train_final,
        "X_test": X_test_scaled.values,
        "y_train": y_train_final,
        "y_test": y_test.values,
        "scaler": scaler,
        "feature_names": list(X.columns),
        "X_test_df": X_test_scaled,  # Keep DataFrame for SHAP
    }


if __name__ == "__main__":
    data = prepare_data()
    print(f"\n✅ Preprocessing complete!")
    print(f"   Training samples : {len(data['X_train']):,}")
    print(f"   Test samples     : {len(data['X_test']):,}")
    print(f"   Features         : {len(data['feature_names'])}")