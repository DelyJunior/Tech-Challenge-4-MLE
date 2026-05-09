"""
inference.py
------------
Módulo de inferência para o modelo LSTM de previsão de preços de ações.

Entrada : lista com os preços de fechamento dos últimos 4 dias
          ex.: [13.40, 14.00, 13.50, 14.10]

Saída   : float — previsão do preço de fechamento do próximo dia

Arquitetura do modelo (config.json):
  - Input shape : (None, 4, 6)  ← 4 timesteps, 6 features
  - LSTM(60, return_sequences=True) → Dropout(0.3)
  - LSTM(50, return_sequences=False) → Dropout(0.3)
  - Dense(25) → Dense(1)

Features usadas no treino (ordem obrigatória):
  Close, Log_Return, Price_Change, Pct_Change, Rolling_Mean, Rolling_Std

Scaler: MinMaxScaler ajustado em 7 colunas (6 features + 1 target)

Artefatos necessários (mesma pasta que main.py):
  - model_weights.h5      → pesos do modelo (Keras 3, indexado por nome)
  - config.json           → arquitetura do modelo
  - scaler_financeiro.pkl → MinMaxScaler do treino
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ── Caminhos dos artefatos ─────────────────────────────────────────────────────
_BASE = Path(os.getenv("ARTIFACTS_DIR", Path(__file__).parent))

MODEL_WEIGHTS_PATH = _BASE / os.getenv("MODEL_WEIGHTS_FILE", "model_weights.h5")
MODEL_CONFIG_PATH  = _BASE / os.getenv("MODEL_CONFIG_FILE",  "config.json")
SCALER_PATH        = _BASE / os.getenv("SCALER_FILE",        "scaler_financeiro.pkl")

# ── Dimensões do modelo ────────────────────────────────────────────────────────
TIMESTEPS  = 4   # janela temporal: exatamente 4 preços de fechamento
N_FEATURES = 6   # Close, Log_Return, Price_Change, Pct_Change, Rolling_Mean, Rolling_Std
N_INPUT    = 4   # número de preços recebidos pelo endpoint (igual a TIMESTEPS)

# ─────────────────────────────────────────────────────────────────────────────
# Carregamento dos artefatos (lazy singleton)
# ─────────────────────────────────────────────────────────────────────────────

_model  = None
_scaler = None


def _load_artifacts():
    """
    Reconstrói o modelo Keras a partir de config.json + model_weights.h5.

    IMPORTANTE: model_weights.h5 foi salvo no formato Keras 3, com pesos
    indexados por nome de layer. É obrigatório usar by_name=True.
    """
    import tensorflow as tf

    for path in (MODEL_WEIGHTS_PATH, MODEL_CONFIG_PATH, SCALER_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Artefato nao encontrado: {path}\n"
                "Coloque model_weights.h5, config.json e scaler_financeiro.pkl "
                "na mesma pasta do main.py (ou configure ARTIFACTS_DIR)."
            )

    with open(MODEL_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    model = tf.keras.models.model_from_json(json.dumps(config))
    model.load_weights(str(MODEL_WEIGHTS_PATH), by_name=True)

    logger.info(
        "Modelo LSTM carregado | input=%s | output=%s",
        model.input_shape,
        model.output_shape,
    )

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    logger.info("Scaler carregado | n_features=%d", scaler.n_features_in_)

    return model, scaler


def _get_artifacts():
    global _model, _scaler
    if _model is None:
        _model, _scaler = _load_artifacts()
    return _model, _scaler


def preload():
    """Carrega os artefatos no startup da API."""
    _get_artifacts()


def is_ready() -> bool:
    return _model is not None and _scaler is not None


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def _build_features(prices: list[float]) -> np.ndarray:
    """
    Constrói a matriz de features (4 x 6) a partir dos 4 preços de fechamento.

    Features (mesma ordem e lógica do notebook de treino):
      [0] Close        — preço de fechamento
      [1] Log_Return   — log(Close_t / Close_{t-1}), zero na primeira linha
      [2] Price_Change — Close_t - Close_{t-1}, zero na primeira linha
      [3] Pct_Change   — variação percentual, zero na primeira linha
      [4] Rolling_Mean — média dos 4 preços (janela inteira)
      [5] Rolling_Std  — desvio padrão dos 4 preços (janela inteira)

    Retorna np.ndarray de shape (4, 6).
    """
    closes = np.array(prices, dtype=float)
    n = len(closes)

    log_return   = np.zeros(n)
    price_change = np.zeros(n)
    pct_change   = np.zeros(n)

    for i in range(1, n):
        log_return[i]   = np.log(closes[i] / closes[i - 1])
        price_change[i] = closes[i] - closes[i - 1]
        pct_change[i]   = (closes[i] - closes[i - 1]) / closes[i - 1]

    rolling_mean = np.full(n, closes.mean())
    rolling_std  = np.full(n, closes.std(ddof=0))

    return np.column_stack([
        closes,
        log_return,
        price_change,
        pct_change,
        rolling_mean,
        rolling_std,
    ])  # shape (4, 6)


# ─────────────────────────────────────────────────────────────────────────────
# Inferência principal
# ─────────────────────────────────────────────────────────────────────────────

def inference(prices: list[float]) -> float:
    """
    Recebe os preços de fechamento dos últimos 4 dias e retorna
    a previsão do preço de fechamento do próximo dia.

    Parâmetros
    ----------
    prices : list[float]
        Lista com exatamente 4 preços de fechamento em ordem cronológica.
        Exemplo: [13.40, 14.00, 13.50, 14.10]

    Retorna
    -------
    float
        Previsão do preço de fechamento do próximo dia.

    Raises
    ------
    ValueError
        Se prices não tiver exatamente 4 elementos ou contiver valores invalidos.
    """
    if len(prices) != N_INPUT:
        raise ValueError(
            f"Sao necessarios exatamente {N_INPUT} precos; recebido {len(prices)}."
        )
    if any(p <= 0 for p in prices):
        raise ValueError("Todos os precos devem ser positivos.")

    model, scaler = _get_artifacts()
    n_total = scaler.n_features_in_   # 7 (6 features + 1 target)

    # 1. Monta features (4, 6)
    features_raw = _build_features(prices)

    # 2. Adiciona coluna de target zerada para compatibilidade com o scaler (4, 7)
    padded = np.hstack([features_raw, np.zeros((N_INPUT, 1))])

    # 3. Normaliza e remove a coluna target
    scaled = scaler.transform(padded)          # (4, 7)
    X      = scaled[:, :-1][np.newaxis, ...]   # (1, 4, 6)

    # 4. Inferência
    pred_scaled = model.predict(X, verbose=0)  # (1, 1)

    # 5. Desnormaliza
    dummy = np.zeros((1, n_total))
    dummy[0, -1] = pred_scaled[0, 0]
    predicted_price = scaler.inverse_transform(dummy)[0, -1]

    return float(predicted_price)


# ── Teste rápido via CLI ───────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = [13.40, 14.00, 13.50, 14.10]

    print("=" * 50)
    print("  Teste de Inferencia - LSTM Preco de Acoes")
    print("=" * 50)
    print(f"Precos de entrada (ultimos {N_INPUT} dias): {sample}")

    resultado = inference(sample)
    print(f"Previsao para o proximo dia: {resultado:.4f}")
