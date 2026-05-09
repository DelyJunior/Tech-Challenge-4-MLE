# LSTM Stock Predictor — API de Predição de Ações

API RESTful com **FastAPI** servindo um modelo **LSTM** para predição do preço de fechamento da **Amazon (AMZN)**. Entregável do **Tech Challenge Fase 4 — Pos Tech MLET**.

---

## Estrutura do Projeto

```
.
├── main.py                    # Aplicação FastAPI (endpoints)
├── inference.py               # Carregamento do modelo e inferência
├── schemas.py                 # Schemas Pydantic (request / response)
├── monitoring.py              # Tracker de métricas em memória
├── requirements.txt           # Dependências Python
├── Dockerfile                 # Container da API
├── docker-compose.yml         # Stack: API + Prometheus + Grafana
│
├── model_weights.h5           # ← pesos do modelo (gerado pelo notebook)
├── config.json                # ← arquitetura do modelo (gerado pelo notebook)
├── scaler_financeiro.pkl      # ← scaler do treino (gerado pelo notebook)
│
└── monitoring/
    ├── prometheus.yml
    └── grafana/
        └── provisioning/
            └── datasources/
                └── prometheus.yml
```

---

## Pré-requisitos

| Ferramenta     | Versão mínima |
|----------------|---------------|
| Python         | 3.11          |
| Docker         | 24            |
| Docker Compose | v2            |

---

## Instalação e Execução

### 1. Gerar os artefatos de ML

Execute o notebook `nn_training.ipynb` até o final. Os artefatos necessários são:

```
model_weights.h5        ← pesos do modelo
config.json             ← arquitetura (Sequential Keras)
scaler_financeiro.pkl   ← MinMaxScaler do treino
```

Coloque todos na mesma pasta do `main.py`.

### 2. Rodar localmente (sem Docker)

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Acesse a documentação interativa em: http://localhost:8000/docs

### 3. Rodar com Docker

```bash
docker build -t lstm-stock-api .

docker run -p 8000:8000 \
  -v $(pwd)/model_weights.h5:/app/model_weights.h5 \
  -v $(pwd)/config.json:/app/config.json \
  -v $(pwd)/scaler_financeiro.pkl:/app/scaler_financeiro.pkl \
  lstm-stock-api
```

### 4. Stack completa com Prometheus + Grafana

```bash
docker compose up --build
```

| Serviço        | URL                            |
|----------------|--------------------------------|
| API            | http://localhost:8000          |
| Swagger UI     | http://localhost:8000/docs     |
| Prometheus     | http://localhost:9090          |
| Grafana        | http://localhost:3000 (admin/admin) |

---

## Endpoints

### `GET /health`

Verifica se a API e o modelo estão operacionais.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_info": {
    "timesteps": 60,
    "n_features": 9,
    "n_input": 4,
    "ticker": "AMZN"
  }
}
```

---

### `GET /metrics`

Métricas de uso acumuladas em memória.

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
  "prices": [185.20, 186.50, 184.30, 187.10]
}
```

| Campo    | Tipo          | Obrigatório | Descrição                                          |
|----------|---------------|-------------|----------------------------------------------------|
| `prices` | `list[float]` | ✅           | Exatamente **4** preços positivos, ordem crescente |

**Response:**
```json
{
  "predicted_close": 188.75,
  "input_prices": [185.20, 186.50, 184.30, 187.10],
  "latency_ms": 92.3
}
```

**Exemplo com curl:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prices": [185.20, 186.50, 184.30, 187.10]}'
```

---

## Monitoramento

### Métricas em memória (`/metrics`)

O módulo `monitoring.py` rastreia em memória de forma thread-safe:
- Total de requisições e erros
- Latência média, P95 e P99
- Janela deslizante de 100 requisições para detecção de pico de erros (alerta no log quando error rate > 20%)

### Prometheus + Grafana

A lib `prometheus-fastapi-instrumentator` expõe métricas no endpoint `/metrics` no formato Prometheus. O Grafana consome via datasource pré-configurado.

Principais métricas disponíveis:
- `http_requests_total` — total de requisições por método e status HTTP
- `http_request_duration_seconds` — histograma de latência
- `http_requests_in_progress` — requisições em andamento

---

## Variáveis de Ambiente

| Variável              | Padrão                | Descrição                              |
|-----------------------|-----------------------|----------------------------------------|
| `ARTIFACTS_DIR`       | pasta do `main.py`    | Diretório onde os artefatos de ML estão|
| `MODEL_WEIGHTS_FILE`  | `model_weights.h5`    | Nome do arquivo de pesos               |
| `MODEL_CONFIG_FILE`   | `config.json`         | Nome do arquivo de configuração        |
| `SCALER_FILE`         | `scaler_financeiro.pkl` | Nome do arquivo do scaler            |
| `TF_CPP_MIN_LOG_LEVEL`| `2`                   | Reduz logs verbosos do TensorFlow      |

---

## Licença

Projeto acadêmico — Pos Tech MLET / FIAP.
