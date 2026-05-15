"""
inference.py
------------
Função de inferência para o modelo LSTM de previsão de preços de ações.

Entrada : lista com os preços de fechamento dos últimos 4 dias
          ex.: [185.20, 186.50, 184.30, 187.10]

Saída   : float — previsão do preço de fechamento do próximo dia
"""

import numpy as np
import pickle
from tensorflow.keras.models import load_model   # type: ignore


# ── Caminhos dos artefatos gerados pelo notebook ──────────────────────────
MODEL_PATH  = "modelo_lstm_acoes.keras"
SCALER_PATH = "scaler_financeiro.pkl"


def _load_artifacts():
    """Carrega modelo, scaler uma única vez."""
    model  = load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


# Cache em memória para não recarregar a cada chamada
_model  = None
_scaler = None


def _get_artifacts():
    global _model, _scaler
    if _model is None:
        _model, _scaler = _load_artifacts()
    return _model, _scaler


# ── Feature engineering ───────────────────────────────────────────────────

def _build_features(prices: list[float]) -> np.ndarray:
    closes = np.array(prices, dtype=float)  # shape (4,)
    n = len(closes)

    log_return   = np.zeros(n)
    price_change = np.zeros(n)
    pct_change   = np.zeros(n)

    for i in range(1, n):
        log_return[i]   = np.log(closes[i] / closes[i - 1])
        price_change[i] = closes[i] - closes[i - 1]
        pct_change[i]   = (closes[i] - closes[i - 1]) / closes[i - 1]

    # ✅ CORREÇÃO: rolling com janela=4, ddof=1 (igual ao pandas padrão)
    rolling_mean = np.array([
        closes[max(0, i-3):i+1].mean()
        for i in range(n)
    ])
    rolling_std = np.array([
        closes[max(0, i-3):i+1].std(ddof=1) if i >= 1 else 0.0
        for i in range(n)
    ])

    matrix = np.column_stack([
        closes,
        log_return,
        price_change,
        pct_change,
        rolling_mean,
        rolling_std,
    ])
    return matrix  # (4, 6)


# ── Função principal ──────────────────────────────────────────────────────

def inference(prices: list[float]) -> float:
    """
    Recebe os preços de fechamento dos últimos 4 dias e retorna
    a previsão do preço de fechamento do próximo dia.

    Parâmetros
    ----------
    prices : list[float]
        Lista com exatamente 4 preços de fechamento em ordem cronológica.
        Ex.: [185.20, 186.50, 184.30, 187.10]

    Retorna
    -------
    float
        Previsão do preço de fechamento do próximo dia.

    Exemplos
    --------
    >>> predicted = inference([185.20, 186.50, 184.30, 187.10])
    >>> print(f"Previsão: R$ {predicted:.2f}")
    """
    if len(prices) != 4:
        raise ValueError(f"Esperado 4 preços, recebido {len(prices)}.")
    if any(p <= 0 for p in prices):
        raise ValueError("Todos os preços devem ser positivos.")

    model, scaler = _get_artifacts()

    n_total_cols = scaler.n_features_in_   # features + target (coluna extra)

    # 1. Construir features brutas (4, 6)
    features_raw = _build_features(prices)   # (4, n_features)

    # 2. Criar array completo com coluna de target zerada para o scaler
    #    O scaler foi ajustado em colunas [features... | target]
    padded = np.hstack([
        features_raw,
        np.zeros((len(features_raw), 1))    # coluna target placeholder
    ])  # (4, n_total_cols)

    # 3. Normalizar com o mesmo scaler do treino
    scaled = scaler.transform(padded)       # (4, n_total_cols)

    # 4. Separar apenas as colunas de features (remover target)
    X = scaled[:, :-1]                      # (4, n_features)
    X = X[np.newaxis, ...]                  # (1, 4, n_features) — batch de 1

    # 5. Predição (normalizada)
    pred_scaled = model.predict(X, verbose=0)   # (1, 1)

    # 6. Desnormalização
    #    Reconstruímos um array cheio de zeros e colocamos a predição
    #    na última coluna (posição do target) para usar inverse_transform
    dummy = np.zeros((1, n_total_cols))
    dummy[0, -1] = pred_scaled[0, 0]
    predicted_price = scaler.inverse_transform(dummy)[0, -1]

    return float(predicted_price)


# ── Teste rápido ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Exemplo de uso — substitua pelos preços reais
    sample_prices = [185.20, 186.50, 184.30, 187.10]

    print("=" * 45)
    print("  Teste de Inferência — LSTM Preço de Ações")
    print("=" * 45)
    print(f"Preços de entrada (últimos 4 dias): {sample_prices}")

    resultado = inference(sample_prices)
    print(f"Previsão para o próximo dia: {resultado:.2f}")
