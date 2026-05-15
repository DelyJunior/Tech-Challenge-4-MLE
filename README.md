# LSTM Stock Predictor — API de Predição de Preços de Ações

API RESTful desenvolvida com **FastAPI** para servir um modelo **LSTM** treinado sobre dados históricos de **16 ações brasileiras** listadas na B3. Entregável do **Tech Challenge Fase 4 — Pos Tech MLET**.

---

## Sobre o Modelo

O modelo foi treinado com dados do **Yahoo Finance** (2018–2026) para as seguintes ações:

`TOTS3.SA` · `LWSA3.SA` · `INTB3.SA` · `BMOB3.SA` · `POSI3.SA` · `NVDC34.SA` · `GOGL34.SA` · `AAPL34.SA` · `MSFT34.SA` · `M1TA34.SA` · `AMZO34.SA` · `A1MD34.SA` · `ITLC34.SA` · `CSCO34.SA` · `ADBE34.SA` · `CRMB34.SA`

### Arquitetura

```
Input  → (4 timesteps × 6 features)
LSTM   → 60 unidades  (return_sequences=True)
Dropout → 0.3
LSTM   → 50 unidades  (return_sequences=False)
Dropout → 0.3
Dense  → 25 unidades
Dense  → 1 unidade    (preço previsto)
```

### Features de entrada (por timestep)

| # | Feature | Descrição |
|---|---------|-----------|
| 1 | `Close` | Preço de fechamento |
| 2 | `Log_Return` | log(Close_t / Close_{t-1}) |
| 3 | `Price_Change` | Close_t − Close_{t-1} |
| 4 | `Pct_Change` | Variação percentual |
| 5 | `Rolling_Mean` | Média dos 4 fechamentos |
| 6 | `Rolling_Std` | Desvio padrão dos 4 fechamentos |

### Split de treino / validação / teste

Divisão feita **dentro de cada ação** para preservar a ordem temporal:

| Split | Proporção |
|-------|-----------|
| Treino | 70% |
| Validação | 15% |
| Teste | 15% |

---

## Estrutura do Projeto

```
files/
├── main.py                    # Aplicação FastAPI
├── inference.py               # Carregamento do modelo e inferência
├── schemas.py                 # Schemas Pydantic (request / response)
├── monitoring.py              # Tracker de métricas em memória
├── requirements.txt           # Dependências Python
├── Dockerfile                 # Container da API
├── docker-compose.yml         # Stack: API + Prometheus + Grafana
├── model_weights.h5           # Pesos do modelo (Keras 3)
├── config.json                # Arquitetura do modelo
├── scaler_financeiro.pkl      # MinMaxScaler do treino
└── monitoring/
    ├── prometheus.yml
    └── grafana/provisioning/datasources/prometheus.yml
```

---

## Requisitos

| Ferramenta | Versão |
|------------|--------|
| Python | 3.11 |
| Docker | 24+ |
| Docker Compose | v2 |

---

## Instalação e Execução

### Localmente (sem Docker)

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Acesse a documentação interativa: http://localhost:8000/docs

### Com Docker

```bash
docker build -t lstm-stock-api .
docker run -p 8000:8000 lstm-stock-api
```

### Stack completa com Prometheus + Grafana

```bash
docker compose up --build
```

| Serviço | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / admin) |

---

## Endpoints

### `GET /health`

Verifica se a API e o modelo estão operacionais.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_info": {
    "timesteps": 4,
    "n_features": 6,
    "n_input": 4
  }
}
```

---

### `GET /metrics`

Métricas de uso e performance acumuladas em memória.

```json
{
  "total_requests": 42,
  "total_errors": 1,
  "error_rate_pct": 2.38,
  "avg_latency_ms": 88.4,
  "p95_latency_ms": 152.1,
  "p99_latency_ms": 210.3
}
```

---

### `POST /predict`

Recebe os **preços de fechamento dos últimos 4 pregões** e retorna a previsão do próximo dia.

**Request:**
```json
{
  "prices": [13.40, 14.00, 13.50, 14.10]
}
```

| Campo | Tipo | Obrigatório | Descrição |
|-------|------|-------------|-----------|
| `prices` | `list[float]` | ✅ | Exatamente **4** preços positivos em ordem cronológica |

> O endpoint aceita exatamente **4 observações**, conforme especificado pelo coordenador do curso. O tamanho da lista está documentado no schema do endpoint e validado automaticamente pelo Pydantic.

**Response:**
```json
{
  "predicted_close": 14.32,
  "input_prices": [13.40, 14.00, 13.50, 14.10],
  "latency_ms": 92.3
}
```

**Exemplo com curl:**
```bash
curl -X POST https://lstm-stock-api-ph0n.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"prices": [13.40, 14.00, 13.50, 14.10]}'
```

---

## Monitoramento (Parte 5 do Tech Challenge)

### Métricas em memória — `/metrics`

O módulo `monitoring.py` rastreia de forma thread-safe:

- Total de requisições e erros
- Latência média, P95 e P99
- Janela deslizante de 100 requisições com alerta automático no log quando a taxa de erro supera 20%

### Prometheus + Grafana

A lib `prometheus-fastapi-instrumentator` expõe métricas no endpoint `/metrics` no formato Prometheus. O Grafana consome via datasource pré-configurado.

| Métrica | Descrição |
|---------|-----------|
| `http_requests_total` | Total de requisições por método e status HTTP |
| `http_request_duration_seconds` | Histograma de latência |
| `http_requests_in_progress` | Requisições em andamento |

---

## Deploy em Produção

A API está disponível em:

```
https://lstm-stock-api-ph0n.onrender.com
```

| URL | Descrição |
|-----|-----------|
| `/docs` | Swagger UI interativo |
| `/health` | Status da API |
| `/metrics` | Métricas de uso |
| `/predict` | Endpoint de predição |

### Atualizar o deploy

Qualquer `git push` na branch `main` dispara um novo deploy automático no Render:

```bash
git add .
git commit -m "update: novos artefatos do modelo"
git push
```

---

## Variáveis de Ambiente

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `ARTIFACTS_DIR` | pasta do `main.py` | Diretório dos artefatos de ML |
| `MODEL_WEIGHTS_FILE` | `model_weights.h5` | Nome do arquivo de pesos |
| `MODEL_CONFIG_FILE` | `config.json` | Nome do arquivo de configuração |
| `SCALER_FILE` | `scaler_financeiro.pkl` | Nome do arquivo do scaler |
| `TF_CPP_MIN_LOG_LEVEL` | `2` | Reduz logs verbosos do TensorFlow |

---

## Licença

Projeto acadêmico — Pos Tech MLET / FIAP.
