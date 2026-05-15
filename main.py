"""
main.py
-------
API RESTful com FastAPI para predição de preços de ações (AMZN) via modelo LSTM.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import inference as inf
from monitoring import metrics_tracker
from schemas import (
    HealthResponse,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)

logger = logging.getLogger(__name__)

# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Iniciando API...")
    yield
    logger.info("Encerrando API.")

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LSTM Stock Price Predictor — AMZN",
    description="API de predição de preços usando modelo LSTM.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "API funcionando"}

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoramento"],
    summary="Status da API",
)
def health():

    loaded = inf.is_ready() if hasattr(inf, "is_ready") else True

    model_info = {}

    if loaded:
        model_info = {
            "ticker": "AMZN",
        }

    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_info=model_info,
    )

@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Monitoramento"],
    summary="Métricas de uso",
)
def metrics():
    return MetricsResponse(**metrics_tracker.summary())

@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Predição"],
    summary="Prever próximo preço de fechamento",
)
def predict(request: PredictRequest):

    t0 = time.perf_counter()

    try:
        predicted = inf.inference(request.prices)

        latency_ms = (time.perf_counter() - t0) * 1000

        metrics_tracker.record(
            latency_ms=latency_ms,
            error=False,
        )

        logger.info(
            "Predição | input=%s | predicted=%.4f | latency=%.1f ms",
            request.prices,
            predicted,
            latency_ms,
        )

        return PredictResponse(
            predicted_close=round(predicted, 4),
            input_prices=request.prices,
            latency_ms=round(latency_ms, 2),
        )

    except ValueError as exc:

        latency_ms = (time.perf_counter() - t0) * 1000

        metrics_tracker.record(
            latency_ms=latency_ms,
            error=True,
        )

        logger.warning("Erro de validação: %s", exc)

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        latency_ms = (time.perf_counter() - t0) * 1000

        metrics_tracker.record(
            latency_ms=latency_ms,
            error=True,
        )

        logger.error(
            "Erro interno: %s",
            exc,
            exc_info=True,
        )

        raise HTTPException(
            status_code=500,
            detail="Erro interno no servidor.",
        ) from exc