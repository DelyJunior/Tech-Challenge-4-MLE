# ──────────────────────────────────────────────────────────────────────────────
# Dockerfile — LSTM Stock Predictor API
#
# Build:
#   docker build -t lstm-stock-api .
#
# Run:
#   docker run -p 8000:8000 \
#     -v $(pwd)/model_weights.h5:/app/model_weights.h5 \
#     -v $(pwd)/config.json:/app/config.json \
#     -v $(pwd)/scaler_financeiro.pkl:/app/scaler_financeiro.pkl \
#     lstm-stock-api
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

LABEL maintainer="Ana Raquel"
LABEL description="FastAPI + LSTM para predição de preços de ações (AMZN)"

# Variáveis de ambiente
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    ARTIFACTS_DIR=/app

WORKDIR /app

# Dependências do sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Dependências Python (camada cacheável)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Código-fonte
COPY main.py inference.py schemas.py monitoring.py ./

# Artefatos de ML (opcionalmente embutidos; preferível via volume em produção)
# COPY model_weights.h5 config.json scaler_financeiro.pkl ./

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 1 worker — TensorFlow não é fork-safe por padrão
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
