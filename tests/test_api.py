"""
API unit tests using FastAPI TestClient.
Run: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

# Mock the predictor so tests don't need actual model files
MOCK_PREDICTION = {
    "is_fraud": False,
    "fraud_probability": 0.04,
    "risk_level": "LOW",
    "inference_time_ms": 12.5,
}
MOCK_EXPLAIN = {
    "is_fraud": False,
    "fraud_probability": 0.04,
    "top_features": [
        {"feature": "V14", "shap_value": 0.15, "direction": "decreases fraud risk"},
        {"feature": "V17", "shap_value": 0.12, "direction": "decreases fraud risk"},
    ],
    "inference_time_ms": 18.3,
}

SAMPLE_TRANSACTION = {
    "Time": 406.0, "Amount": 149.62,
    **{f"V{i}": 0.0 for i in range(1, 29)}
}


@pytest.fixture
def client():
    with patch("api.predictor.predictor") as mock_pred:
        mock_pred._loaded = True
        mock_pred.predict.return_value = MOCK_PREDICTION
        mock_pred.predict_batch.return_value = [MOCK_PREDICTION]
        mock_pred.explain.return_value = MOCK_EXPLAIN

        from api.main import app
        with TestClient(app) as c:
            yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_predict_single(client):
    resp = client.post("/predict", json=SAMPLE_TRANSACTION)
    assert resp.status_code == 200
    data = resp.json()
    assert "is_fraud" in data
    assert "fraud_probability" in data
    assert 0 <= data["fraud_probability"] <= 1
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert data["inference_time_ms"] > 0


def test_predict_batch(client):
    resp = client.post("/predict/batch", json=[SAMPLE_TRANSACTION])
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 1


def test_predict_batch_too_large(client):
    big_batch = [SAMPLE_TRANSACTION] * 1001
    resp = client.post("/predict/batch", json=big_batch)
    assert resp.status_code == 400


def test_explain(client):
    resp = client.post("/explain", json=SAMPLE_TRANSACTION)
    assert resp.status_code == 200
    data = resp.json()
    assert "top_features" in data
    assert isinstance(data["top_features"], list)
    assert len(data["top_features"]) > 0
    assert "feature" in data["top_features"][0]
    assert "shap_value" in data["top_features"][0]


def test_invalid_amount(client):
    bad = {**SAMPLE_TRANSACTION, "Amount": -10}
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422  # Pydantic validation error
