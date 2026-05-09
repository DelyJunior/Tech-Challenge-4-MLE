"""
monitoring.py
-------------
Monitoramento em memória da API (thread-safe).

Rastreia:
  • Total de requisições e erros
  • Histórico de latências para percentis (P95, P99)
  • Janela deslizante para detecção de pico de erros (alerta no log)

Parte 5 do Tech Challenge — Escalabilidade e Monitoramento.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# ── Configurações ──────────────────────────────────────────────────────────────
_MAX_LATENCY_HISTORY  = 10_000   # últimas N latências mantidas em memória
_ALERT_ERROR_RATE     = 0.20     # alerta se error rate > 20 % na janela deslizante
_SLIDING_WINDOW_SIZE  = 100      # tamanho da janela deslizante


@dataclass
class MetricsTracker:
    """Tracker de métricas de performance da API."""

    _lock:           threading.Lock     = field(default_factory=threading.Lock, init=False, repr=False)
    _total_requests: int                = field(default=0,   init=False)
    _total_errors:   int                = field(default=0,   init=False)
    _latencies:      deque[float]       = field(default_factory=lambda: deque(maxlen=_MAX_LATENCY_HISTORY), init=False)
    _sliding_errors: deque[int]         = field(default_factory=lambda: deque(maxlen=_SLIDING_WINDOW_SIZE),  init=False)

    # ── Registro ───────────────────────────────────────────────────────────────

    def record(self, latency_ms: float, error: bool = False) -> None:
        """Registra uma requisição com latência e status de erro."""
        with self._lock:
            self._total_requests += 1
            self._latencies.append(latency_ms)
            if error:
                self._total_errors += 1
                self._sliding_errors.append(1)
            else:
                self._sliding_errors.append(0)

        self._maybe_alert()

    def _maybe_alert(self) -> None:
        """Dispara alerta se a taxa de erro recente ultrapassar o threshold."""
        with self._lock:
            window = list(self._sliding_errors)

        if len(window) < 10:
            return  # amostra insuficiente

        rate = sum(window) / len(window)
        if rate > _ALERT_ERROR_RATE:
            logger.warning(
                "[ALERTA DE MONITORAMENTO] Taxa de erro recente: %.1f%% "
                "(limiar: %.0f%% | janela: %d req)",
                rate * 100,
                _ALERT_ERROR_RATE * 100,
                len(window),
            )

    # ── Resumo ─────────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        """Retorna dicionário com as métricas acumuladas."""
        with self._lock:
            total     = self._total_requests
            errors    = self._total_errors
            latencies = list(self._latencies)

        error_rate = (errors / total * 100) if total > 0 else 0.0

        if latencies:
            avg = float(np.mean(latencies))
            p95 = float(np.percentile(latencies, 95))
            p99 = float(np.percentile(latencies, 99))
        else:
            avg = p95 = p99 = 0.0

        return {
            "total_requests": total,
            "total_errors":   errors,
            "error_rate_pct": round(error_rate, 2),
            "avg_latency_ms": round(avg, 2),
            "p95_latency_ms": round(p95, 2),
            "p99_latency_ms": round(p99, 2),
        }

    def reset(self) -> None:
        """Zera todos os contadores (útil para testes unitários)."""
        with self._lock:
            self._total_requests = 0
            self._total_errors   = 0
            self._latencies.clear()
            self._sliding_errors.clear()


# Instância global compartilhada pela aplicação
metrics_tracker = MetricsTracker()
