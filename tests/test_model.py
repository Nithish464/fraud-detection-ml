"""
Model unit tests — preprocessing and feature engineering.
Run: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from data_preprocessing import engineer_features


def make_sample_df(n=10):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Time":   rng.uniform(0, 172800, n),
        "Amount": rng.uniform(0.01, 5000, n),
        **{f"V{i}": rng.normal(0, 1, n) for i in range(1, 29)},
        "Class": rng.integers(0, 2, n),
    })
    return df


def test_engineer_features_columns():
    df = make_sample_df()
    result = engineer_features(df)
    assert "Hour"      in result.columns
    assert "IsNight"   in result.columns
    assert "LogAmount" in result.columns
    assert "AmountBin" in result.columns
    # Original columns dropped
    assert "Time"   not in result.columns
    assert "Amount" not in result.columns


def test_engineer_features_hour_range():
    df = make_sample_df(100)
    result = engineer_features(df)
    assert result["Hour"].between(0, 23).all()


def test_engineer_features_log_amount_nonneg():
    df = make_sample_df(100)
    result = engineer_features(df)
    assert (result["LogAmount"] >= 0).all()


def test_engineer_features_is_night_binary():
    df = make_sample_df(100)
    result = engineer_features(df)
    assert set(result["IsNight"].unique()).issubset({0, 1})


def test_engineer_features_no_nulls():
    df = make_sample_df(50)
    result = engineer_features(df)
    assert result.isnull().sum().sum() == 0
