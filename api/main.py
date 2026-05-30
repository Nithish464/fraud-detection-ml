"""
FastAPI application — Real-Time Fraud Detection API
Run: uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

import json
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from .schemas import (
    TransactionRequest, PredictionResponse,
    ExplainResponse, HealthResponse, MetricsResponse
)
from .predictor import predictor

REPORTS_DIR = Path(__file__).parent.parent / "reports"


# ── Lifespan: load model once on startup ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load()
    yield
    logger.info("Shutting down...")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="""
## 🛡️ Real-Time Fraud Detection

Detect fraudulent credit card transactions in **< 50ms** using XGBoost + SHAP.

### Endpoints
- **POST /predict** — Single transaction prediction
- **POST /predict/batch** — Batch predictions
- **POST /explain** — Prediction + SHAP explanation
- **GET /health** — API health check
- **GET /metrics** — Model performance metrics
    """,
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Check if API and model are ready."""
    return HealthResponse(
        status="healthy",
        model_loaded=predictor._loaded,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["System"])
async def metrics():
    """Return model evaluation metrics from last training run."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics not found. Run src/evaluate_model.py first."
        )
    with open(metrics_path) as f:
        data = json.load(f)
    return MetricsResponse(**{k: data[k] for k in MetricsResponse.model_fields})


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(transaction: TransactionRequest):
    """
    Predict whether a single transaction is fraudulent.

    Returns fraud probability, risk level, and inference time.
    """
    try:
        result = predictor.predict(transaction.model_dump())
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=list[PredictionResponse], tags=["Prediction"])
async def predict_batch(transactions: list[TransactionRequest]):
    """Predict a batch of transactions (max 1000)."""
    if len(transactions) > 1000:
        raise HTTPException(status_code=400, detail="Max batch size is 1000")
    try:
        results = predictor.predict_batch([t.model_dump() for t in transactions])
        return [PredictionResponse(**r) for r in results]
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
async def explain(transaction: TransactionRequest):
    """
    Predict + explain using SHAP values.

    Returns top 10 features driving the prediction with direction and magnitude.
    This is the key explainability endpoint — shows WHY a transaction was flagged.
    """
    try:
        result = predictor.explain(transaction.model_dump())
        return ExplainResponse(**result)
    except Exception as e:
        logger.error(f"Explain error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
