"""
schemas.py
----------
Schemas Pydantic para validação de entrada e saída da API.

Contrato do endpoint /predict (conforme orientação do professor):
  - Entrada: lista de exatamente 4 preços de fechamento
             ex.: [185.20, 186.50, 184.30, 187.10]
  - Saída  : preço previsto + latência
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────────────────
# Request
# ─────────────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """
    Corpo da requisição de predição.

    Forneça os preços de **fechamento dos últimos 4 pregões** em ordem
    cronológica (do mais antigo para o mais recente).

    Exemplo:
        `[185.20, 186.50, 184.30, 187.10]`
    """

    prices: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description=(
            "Lista com exatamente 4 preços de fechamento em ordem cronológica "
            "(mais antigo → mais recente). Todos os valores devem ser positivos."
        ),
        examples=[[185.20, 186.50, 184.30, 187.10]],
    )

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError(
                f"São necessários exatamente 4 preços; recebido {len(v)}."
            )
        for i, p in enumerate(v):
            if p <= 0:
                raise ValueError(
                    f"Preço na posição [{i}] inválido ({p}): deve ser positivo."
                )
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "prices": [185.20, 186.50, 184.30, 187.10]
            }
        }
    }


# ─────────────────────────────────────────────────────────────────────────────
# Responses
# ─────────────────────────────────────────────────────────────────────────────

class PredictResponse(BaseModel):
    """Resposta com o preço de fechamento previsto para o próximo pregão."""

    predicted_close: float = Field(
        ...,
        description="Preço de fechamento previsto para o próximo dia (USD).",
        examples=[188.75],
    )
    input_prices: list[float] = Field(
        ...,
        description="Os 4 preços de entrada recebidos (eco para rastreabilidade).",
    )
    latency_ms: float = Field(
        ...,
        description="Tempo total de inferência em milissegundos.",
    )


class HealthResponse(BaseModel):
    """Status de saúde da API."""

    status: str = Field(..., description="'ok' quando a API está operacional.")
    model_loaded: bool = Field(..., description="True se o modelo foi carregado.")
    model_info: dict = Field(default_factory=dict, description="Informações do modelo.")


class MetricsResponse(BaseModel):
    """Métricas de uso e performance da API."""

    total_requests: int = Field(..., description="Total de requisições recebidas.")
    total_errors: int   = Field(..., description="Total de erros retornados.")
    error_rate_pct: float = Field(..., description="Taxa de erro em porcentagem.")
    avg_latency_ms: float = Field(..., description="Latência média (ms).")
    p95_latency_ms: float = Field(..., description="Percentil 95 da latência (ms).")
    p99_latency_ms: float = Field(..., description="Percentil 99 da latência (ms).")
