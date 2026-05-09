"""
main.py
-------
API RESTful com FastAPI para predição de preços de ações (AMZN) via modelo LSTM.

Endpoints:
  GET  /health    → status da API e do modelo
  GET  /metrics   → métricas de uso e latência
  POST /predict   → recebe lista de 4 preços → retorna previsão do próximo dia

Tech Challenge Fase 4 — Pos Tech MLET
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import inference as inf
from monitoring import metrics_tracker
from schemas import HealthResponse, MetricsResponse, PredictRequest, PredictResponse

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega os artefatos de ML ao iniciar a API."""
    logger.info("Iniciando API — carregando modelo LSTM e scaler...")
    try:
        inf.preload()
        logger.info("Modelo e scaler carregados com sucesso.")
    except FileNotFoundError as exc:
        logger.error("ARTEFATO NÃO ENCONTRADO: %s", exc)
        logger.error(
            "Coloque model_weights.h5, config.json e scaler_financeiro.pkl "
            "na mesma pasta do main.py antes de iniciar a API."
        )
        # A API sobe mesmo assim; /health indicará model_loaded=False
    yield
    logger.info("Encerrando API.")


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="LSTM Stock Price Predictor — AMZN",
    description="""
## API de Predição de Preços de Ações

Modelo **LSTM** treinado sobre dados históricos da **Amazon (AMZN)**.

### Como usar o endpoint `/predict`

Forneça os preços de fechamento dos **últimos 4 pregões** em ordem cronológica:

```json
{ "prices": [185.20, 186.50, 184.30, 187.10] }
```

A API retornará o preço de fechamento previsto para o **próximo dia útil**.

> **Nota:** A lista deve conter exatamente **4 valores** positivos (conforme
> especificado pelo coordenador do Tech Challenge).
    """,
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
    """
    Verifica se a API está operacional e se o modelo foi carregado corretamente.
    """
    loaded = inf.is_ready()
    model_info = {}
    if loaded:
        model_info = {
            "timesteps":  inf.TIMESTEPS,
            "n_features": inf.N_FEATURES,
            "n_input":    inf.N_INPUT,
            "ticker":     "AMZN",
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
    """
    Retorna métricas acumuladas de uso da API:
    total de requisições, taxa de erro, latência média, P95 e P99.
    """
    return MetricsResponse(**metrics_tracker.summary())


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Predição"],
    summary="Prever próximo preço de fechamento",
)
def predict(request: PredictRequest):
    """
    Recebe os **preços de fechamento dos últimos 4 pregões** e retorna a
    previsão do preço de fechamento do **próximo dia**.

    ### Formato da entrada

    | Campo    | Tipo          | Descrição                                          |
    |----------|---------------|----------------------------------------------------|
    | `prices` | `list[float]` | Exatamente **4** preços positivos, ordem crescente |

    ### Exemplo

    ```json
    { "prices": [185.20, 186.50, 184.30, 187.10] }
    ```

    ### Resposta

    ```json
    {
      "predicted_close": 188.75,
      "input_prices": [185.20, 186.50, 184.30, 187.10],
      "latency_ms": 92.3
    }
    ```
    """
    if not inf.is_ready():
        raise HTTPException(
            status_code=503,
            detail=(
                "Modelo não disponível. Verifique se os artefatos "
                "(model_weights.h5, config.json, scaler_financeiro.pkl) "
                "estão presentes e reinicie a API."
            ),
        )

    t0 = time.perf_counter()
    try:
        predicted = inf.inference(request.prices)
        latency_ms = (time.perf_counter() - t0) * 1000
        metrics_tracker.record(latency_ms=latency_ms, error=False)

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
        metrics_tracker.record(latency_ms=latency_ms, error=True)
        logger.warning("Erro de validação: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        metrics_tracker.record(latency_ms=latency_ms, error=True)
        logger.error("Erro interno: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Erro interno no servidor.") from exc
