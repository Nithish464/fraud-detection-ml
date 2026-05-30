"""Pydantic request/response schemas for the fraud detection API."""

from pydantic import BaseModel, Field
from typing import Optional


class TransactionRequest(BaseModel):
    """Single transaction prediction request."""
    Time: float   = Field(..., description="Seconds elapsed since first transaction")
    Amount: float = Field(..., ge=0, description="Transaction amount in USD")
    V1:  float = 0.0
    V2:  float = 0.0
    V3:  float = 0.0
    V4:  float = 0.0
    V5:  float = 0.0
    V6:  float = 0.0
    V7:  float = 0.0
    V8:  float = 0.0
    V9:  float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 406.0,
                "Amount": 149.62,
                "V1": -1.3598071, "V2": -0.0727811, "V3": 2.5363467,
                "V4": 1.3781553,  "V5": -0.3383208, "V6": 0.4623878,
                "V7": 0.2395986,  "V8": 0.0986979,  "V9": 0.3637870,
                "V10": 0.0907942, "V11": -0.5515995, "V12": -0.6178009,
                "V13": -0.9913898,"V14": -0.3111693, "V15": 1.4681770,
                "V16": -0.4704005,"V17": 0.2079713,  "V18": 0.0257905,
                "V19": 0.4039936, "V20": 0.2514121,  "V21": -0.0183062,
                "V22": 0.2778376, "V23": -0.1104740,  "V24": 0.0669281,
                "V25": 0.1285395, "V26": -0.1891148,  "V27": 0.1335584,
                "V28": -0.0210530
            }
        }


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0, le=1)
    risk_level: str          = Field(..., description="LOW / MEDIUM / HIGH / CRITICAL")
    inference_time_ms: float
    transaction_id: Optional[str] = None


class ExplainResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    top_features: list[dict]   # [{"feature": "V14", "shap_value": -0.83, "direction": "decreases fraud risk"}]
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "1.0.0"


class MetricsResponse(BaseModel):
    roc_auc: float
    fraud_f1: float
    fraud_precision: float
    fraud_recall: float
    accuracy: float
    threshold: float
