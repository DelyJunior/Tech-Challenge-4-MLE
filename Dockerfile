# ──────────────────────────────────────────────────────────────────────────────
# Dockerfile — LSTM Stock Predictor API
#
# Build local:
#   docker build -t lstm-stock-api .
#   docker run -p 8000:8000 lstm-stock-api
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="Ana Raquel"
LABEL description="FastAPI + LSTM para predição de preços de ações"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Código-fonte
COPY main.py inference.py schemas.py monitoring.py ./

# Artefatos de ML — obrigatório para Render e outros PaaS
COPY modelo_lstm_acoes.keras ./modelo_lstm_acoes.keras
COPY scaler_financeiro.pkl ./

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
