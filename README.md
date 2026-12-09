<div align="center">

# EvalOps

### Evaluation and Observability for LLM and RAG Applications

**Evaluate before release, trace production traffic, and detect quality, latency, and cost regressions automatically.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)

</div>

---

## Overview

EvalOps is an end-to-end platform for testing and operating probabilistic LLM systems. LLM outputs cannot always be validated with a simple `actual == expected` assertion, so EvalOps combines deterministic metrics, optional LLM-based judges, statistical regression gates, production tracing, online evaluation, alerting, and an operational dashboard.

It supports:

- **Pre-release evaluation** — run versioned golden datasets against a demo RAG or any HTTP target.
- **CI regression gates** — compare a candidate run with a committed baseline and fail a pull request on regressions.
- **Production tracing** — collect nested traces and spans containing latency, model usage, tokens, cost, errors, inputs, and outputs.
- **Online evaluation** — score live traces deterministically and sample them for a configured LLM judge.
- **Monitoring** — detect quality drops, latency or cost increases, error spikes, refusal spikes, drift, and missing traffic.
- **Human judge calibration** — compare judge scores with binary human labels using agreement and Cohen's kappa.
- **Persistent operation** — use SQLite locally or PostgreSQL/Supabase in production.

## Core capabilities

| Area | What is included |
|---|---|
| Versioned datasets | Immutable dataset versions, content fingerprints, and item-level metadata |
| Retrieval metrics | Recall@k, precision@k, hit rate, MRR, nDCG@k, context precision |
| Answer metrics | Faithfulness, answer relevance, keyword coverage, citations, refusals, exact match, token F1, JSON validity |
| Judge support | Rubric prompts, repeated samples, median scoring, agreement flags, pairwise comparison, heuristic/Gemini providers |
| Regression gates | Paired bootstrap confidence intervals, hard drops, minimums/floors, latency/cost/error rules |
| Failure diagnosis | Target errors, missed retrieval, wrong refusal, over-refusal, unfaithful/incomplete answers, successful answers |
| Tracing SDK | Context-local traces and nested spans, batching, bounded queues, retries, backpressure, and exception preservation |
| API and dashboard | FastAPI management endpoints and a Streamlit operations UI |
| Storage | SQLite for local/offline use and PostgreSQL/Supabase for deployed use |
| Security | SHA-256 API-key storage, ingest/admin roles, PII redaction, rate limits, body limits, SSRF host allow-listing |

## Architecture

```text
Application instrumented with evalops.tracing
  |  Tracer / HttpSink / batched ingest  (ingest key)
  v
FastAPI API
  |-- Authentication and rate limiting
  |-- Trace, dataset, run, label, key, and alert endpoints
  |-- Shared SQLite or PostgreSQL store
  v
Database-backed queue and worker
  |-- Evaluation runs
  |-- Online trace scoring
  |-- Alert monitoring and retention
  v
Streamlit dashboard
  |-- Overview, traces, runs, comparisons, datasets, alerts
  +-- Admin API key authentication

GitHub Actions
  +-- pytest suite
  +-- evalops ci against eval/baseline.json
```

### How evaluation works

1. A golden dataset is loaded or created.
2. EvalOps submits an evaluation run for a demo target or an HTTP application.
3. Every dataset item is executed concurrently while preserving result order.
4. Deterministic metrics, and optionally a judge, score each item.
5. Results are aggregated and stored with failure attribution.
6. A compare/gate operation rejects runs created from incompatible dataset fingerprints and applies metric and operations rules.

### Project layout

```text
src/evalops/
  api.py             FastAPI routes and application factory
  cli.py             Click command-line interface
  tracing.py         In-process tracing SDK and background HTTP batching
  service.py         Shared application and evaluation service
  runner.py          Dataset execution, metrics, and failure diagnosis
  gate.py            Statistical pass/fail regression rules
  stats.py           Paired bootstrap and Wilson interval helpers
  monitor.py         Alert rule evaluation
  online.py          Online trace scoring and judge sampling
  model.py           Pydantic API/data models
  config.py          Environment-based configuration
  auth.py            API-key and rate-limit implementation
  redact.py          Payload redaction and truncation
  targets.py         Demo/HTTP target adapters
  demo_rag.py        Offline BM25 + extractive demo RAG
  metrics/           Retrieval, answer, and judge metrics
  store/             SQLite/PostgreSQL storage implementations

dashboard/app.py     Streamlit UI

eval/baseline.json   Committed CI baseline
sample/
  golden.json        Demo golden dataset (42 questions)
  docs/              Ten invented documentation topics
examples/
  instrument_demo_app.py  SDK instrumentation example
scripts/
  smoked_deployed.py      Deployed-service smoke test
supabase/migrations/
  001_init.sql       PostgreSQL/Supabase schema and RLS setup
tests/               pytest unit and integration tests
.github/workflows/   Test and evaluation-gate CI
Dockerfile           Shared API/dashboard image
 docker-compose.yml   PostgreSQL, API, and dashboard stack
render.yaml          Render API and dashboard services
```

## Technology stack

- **Python 3.12+**
- **Click** for the `evalops` CLI
- **FastAPI** and **Uvicorn** for the HTTP API
- **Pydantic 2** for configuration and request models
- **NumPy** for statistical calculations
- **SQLite** or **PostgreSQL/Supabase** through `psycopg 3`
- **Streamlit**, **Pandas**, and **Requests** for the dashboard
- **Google Gen AI** for optional Gemini judging
- **Docker/Compose** and **Render** for deployment
- **GitHub Actions** for tests and AI regression gates

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for the recommended local setup
- Docker and Docker Compose for the full local stack
- Optional: a PostgreSQL/Supabase database and Gemini API key

## Quick start: offline demo

The shortest setup requires no API key and uses the in-memory demo RAG.

```bash
git clone https://github.com/kaviyarasan-R-K/llm-evalops.git
cd llm-evalops

uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

pytest -q
uv run evalops demo
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

The demo prints a nine-section tour covering datasets, metrics, judging, regressions, tracing, and other platform features.

## Run the CI gate locally

Write the baseline once from a known-good target:

```bash
uv run evalops ci \
  --golden sample/golden.json \
  --target demo:v1 \
  --baseline eval/baseline.json \
  --write-baseline
```

Compare the built-in bad retrieval variant:

```bash
uv run evalops ci \
  --golden sample/golden.json \
  --target demo:v3-bad-query \
  --baseline eval/baseline.json
```

Exit status is `0` for pass and `1` for regression. Use `--markdown report.md` to write a PR-ready report. Custom metric rules can be supplied as JSON with `--rules`.

The gate uses an in-memory SQLite database, so it does not require a server or external database.

## Full Docker Compose stack

```bash
cp .env.example .env
# Set POSTGRES_PASSWORD and EVALOPS_BOOTSTRAP_ADMIN_KEY in .env.
docker compose up --build
```

Services:

| Service | Address | Purpose |
|---|---|---|
| API | http://localhost:8001 | EvalOps FastAPI service |
| Dashboard | http://localhost:8501 | Streamlit UI |
| PostgreSQL | local Docker volume | Persistent `pgvector/pgvector:pg16` database |

The dashboard will ask for an admin API key. If `EVALOPS_BOOTSTRAP_ADMIN_KEY` is configured, it is bootstrapped into the database and can be used immediately.

Stop the stack:

```bash
docker compose down
```

Remove local database data as well:

```bash
docker compose down -v
```

## Local API and SQLite

Install the server extra and initialize a local database:

```bash
uv pip install -e ".[serve]"
export EVALOPS_SQLITE_PATH=data/evalops.db
export EVALOPS_BOOTSTRAP_ADMIN_KEY=ek_local_admin
uv run evalops init-db
uv run evalops serve --host 0.0.0.0 --port 8000
```

On Windows PowerShell:

```powershell
$env:EVALOPS_SQLITE_PATH="data/evalops.db"
$env:EVALOPS_BOOTSTRAP_ADMIN_KEY="ek_local_admin"
uv run evalops init-db
uv run evalops serve --host 0.0.0.0 --port 8000
```

Open:

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/healthz
- Readiness: http://localhost:8000/readyz
- Metrics: http://localhost:8000/metrics

Run the dashboard separately:

```bash
uv pip install -e ".[ui]"
export EVALOPS_API_URL=http://localhost:8000
uv run streamlit run dashboard/app.py
```

## Configuration

Copy `.env.example` when using Docker Compose:

```dotenv
POSTGRES_PASSWORD=change-me-local-only
EVALOPS_BOOTSTRAP_ADMIN_KEY=
EVALOPS_JUDGE_PROVIDER=heuristic
GEMINI_API_KEY=
```

Important environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `EVALOPS_DATABASE_URL` | empty | PostgreSQL URL; otherwise SQLite is used |
| `EVALOPS_SQLITE_PATH` | `data/evalops.db` | Local SQLite file |
| `EVALOPS_BOOTSTRAP_ADMIN_KEY` | empty | Admin key bootstrapped at startup |
| `EVALOPS_JUDGE_PROVIDER` | `heuristic` | `heuristic` or `gemini` |
| `GEMINI_API_KEY` | empty | Required when the Gemini judge provider is used |
| `EVALOPS_RETENTION_DAYS` | `30` | Trace retention window |
| `EVALOPS_ONLINE_SAMPLE_RATE` | `0.1` | Fraction of eligible traces selected for online scoring |
| `EVALOPS_ONLINE_JUDGE_BUDGET_PER_HOUR` | `50` | Hourly judge call budget |
| `EVALOPS_ALLOWED_TARGET_HOSTS` | empty | Comma-separated hosts allowed for HTTP evaluation targets |
| `EVALOPS_TARGET_BEARER` | empty | Bearer token sent to evaluation HTTP targets |
| `EVALOPS_METRICS_TOKEN` | empty | Optional bearer token for `/metrics` |
| `EVALOPS_INLINE_WORKER` | `false` | Run evaluation/maintenance work on an API background thread |
| `EVALOPS_MAX_BODY_BYTES` | `5000000` | Maximum HTTP request body size |
| `EVALOPS_REDact_PII` | `true` | Payload PII redaction setting |
| `EVALOPS_DEMO_DOCS_DIR` | `sample/docs` | Documents used by demo targets |

Environment names are generated from `Settings` field names with an `EVALOPS_` prefix. Unknown/extra fields are rejected.

## Evaluate an application

An evaluation target must be a built-in demo such as `demo:v1` or an HTTP endpoint on an explicitly allow-listed host.

The endpoint receives:

```json
{"question":"What does the project support?"}
```

and should return:

```json
{
  "answer": "It supports versioned evaluation and tracing.",
  "contexts": [
    {"doc_id": "features.md", "text": "Supporting context text"}
  ],
  "model": "your-model-name",
  "tokens_in": 120,
  "tokens_out": 30,
  "cost_usd": 0.001
}
```

Allow the host and optionally configure a target bearer token:

```bash
export EVALOPS_ALLOWED_TARGET_HOSTS=my-rag-app.example.com
export EVALOPS_TARGET_BEARER=your-target-token

uv run evalops eval \
  --dataset golden \
  --target https://my-rag-app.example.com/v1/chat \
  --name production-candidate \
  --judge
```

Cloud metadata, link-local, multicast, and unspecified IP targets are rejected even if a host allow-list contains them.

## CLI reference

| Command | Purpose |
|---|---|
| `evalops init-db` | Initialize the database and optional bootstrap admin key |
| `evalops key create` | Create an ingest or admin API key |
| `evalops dataset-load PATH` | Load a golden JSON dataset |
| `evalops eval` | Execute an evaluation inline |
| `evalops gate` | Compare two stored runs and return pass/fail |
| `evalops ci` | Offline baseline/golden-set gate for CI |
| `evalops labels-export` | Export evaluation answers to CSV for human labeling |
| `evalops labels-import` | Import binary human labels |
| `evalops calibrate` | Calculate judge-human agreement and kappa |
| `evalops monitor` | Score traces and evaluate monitoring rules |
| `evalops purge` | Delete traces older than the retention setting |
| `evalops worker` | Run the database-backed job worker |
| `evalops serve` | Start the FastAPI server |
| `evalops migration` | Print PostgreSQL migration SQL |
| `evalops demo` | Run the offline demonstration |
| `evalops --help` | Show all commands |

## Instrument an application

```python
from evalops.tracing import Tracer, HttpSink

tracer = Tracer(
    HttpSink(
        "https://your-evalops-api.example.com",
        api_key="ek_ingest_key",
    ),
    env="prod",
    release="v1",
)

with tracer.trace("chat", user_id="u1", input=question) as trace:
    with tracer.span("retrieve", kind="retrieval", input=question) as span:
        passages = search(question)
        span.set(output=[{"doc_id": p.id, "text": p.text} for p in passages])

    with tracer.span("generate", kind="llm", model="your-model") as span:
        answer = call_llm(question, passages)
        span.set(output=answer, tokens_in=812, tokens_out=140)

    trace.set(output=answer)

tracer.flush()
```

The SDK never propagates sink failures and exceptions inside application code are re-raised. `HttpSink` batches traces on a daemon thread, has a bounded queue, drops traces under sustained backpressure, and retries only server errors and HTTP `429` responses.

For an offline example:

```bash
python examples/instrument_demo_app.py
```

To send real traces:

```bash
EVALOPS_URL=https://your-api.example.com \
EVALOPS_INGEST_KEY=ek_ingest_key \
python examples/instrument_demo_app.py
```

## API reference

`/healthz`, `/readyz`, and optionally `/metrics` do not require normal API-key authentication. Trace reads and configuration changes require an admin key. Ingest and admin keys may submit traces.

```http
Authorization: Bearer ek_...
```

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/ingest` | Batch traces |
| `GET` | `/v1/traces` | Filter traces |
| `GET` | `/v1/traces/{id}` | Trace detail with spans and scores |
| `POST` | `/v1/scores` | Add a score to a trace, span, or result |
| `POST` / `GET` | `/v1/datasets` | Create/list datasets |
| `POST` / `GET` | `/v1/eval-runs` | Submit/list evaluation runs |
| `GET` | `/v1/eval-runs/{id}` | Run status and summary |
| `GET` | `/v1/eval-runs/{id}/compare/{baseline}` | Compare/gate runs |
| `POST` / `GET` | `/v1/labels` | Store human labels |
| `GET` | `/v1/eval-runs/{id}/calibration` | Judge calibration |
| `POST` / `GET` | `/v1/prompts` | Store/list prompt versions |
| `GET` | `/v1/prompts/{name}` | Retrieve a prompt version |
| `GET` | `/v1/overview` | Monitoring overview |
| `GET` | `/v1/alerts` | Recent alerts |
| `POST` | `/v1/monitor/run` | Execute monitoring rules |
| `POST` / `GET` / `DELETE` | `/v1/keys` | Manage API keys |
| `GET` | `/healthz`, `/readyz`, `/metrics` | Operational endpoints |

## Demo variants

The offline RAG in `src/evalops/demo_rag.py` provides four variants:

| Variant | Behavior | Expected gate result |
|---|---|---|
| `demo:v1` | Baseline retrieval and refusal settings | Pass |
| `demo:v4-more-context` | Retrieves six passages instead of four | Harmless change; pass |
| `demo:v2-over-refusal` | Requires 70% support, so it refuses valid questions too often | Fail refusal-accuracy floor |
| `demo:v3-bad-query` | Truncates queries to the first two words | Fail MRR/retrieval behavior |

The golden set contains 42 questions across 10 demo documents, including 5 intentionally unanswerable questions.

## PostgreSQL and Supabase

Set `EVALOPS_DATABASE_URL` to a PostgreSQL/Supabase pooler connection string:

```bash
export EVALOPS_DATABASE_URL='postgresql://user:password@host:6543/postgres?sslmode=require'
export EVALOPS_BOOTSTRAP_ADMIN_KEY='ek_production_admin'
uv run evalops init-db
uv run evalops serve
```

For Supabase:

1. Run `evalops migration`, or execute `supabase/migrations/001_init.sql`.
2. Prefer the Supabase transaction pooler connection string when deploying from Render.
3. Configure the database URL and bootstrap admin key as service secrets.
4. Keep `EVALOPS_INLINE_WORKER=true` for a small deployment or run `evalops worker` separately.

Tables cover projects, API keys, traces, spans, scores, datasets, dataset items, evaluation runs/results, jobs, prompts, and alerts. PostgreSQL setup enables row-level security and revokes Supabase `anon`/`authenticated` table access.

## Security and privacy

- API keys are generated with an `ek_` prefix and only their SHA-256 hash is stored.
- Keys have `ingest` or `admin` roles; trace/configuration reads require admin access.
- Trace payloads can have PII redacted, with truncation limits.
- HTTP ingest uses a bounded body size and per-key token-bucket rate limiting.
- Evaluation HTTP targets require an explicit host allow-list.
- Database rows are partitioned by project in application queries.
- Supabase migration SQL enables RLS and revokes public role access.
- Never commit API keys, database credentials, Gemini credentials, or target bearer tokens.

## Monitoring

EvalOps can score traces in an overview window and evaluate rules for:

- Error rate
- Latency ratio and absolute p95 ceiling
- Cost per hour
- Quality score drops
- Refusal spikes
- PSI-style input drift
- Dead-man/no-traffic checks

Run monitoring manually:

```bash
uv run evalops monitor
```

Or call `POST /v1/monitor/run` with an admin key. Fire suppression uses alert cooldowns to avoid repeatedly creating the same alert.

## Deployed smoke test

```bash
export EVALOPS_URL=https://your-api.example.com
export EVALOPS_ADMIN_KEY=ek_admin_key
python scripts/smoked_deployed.py
```

The script is intentionally live-infrastructure-only. It checks health, readiness, authentication, trace ingestion/readback, PII redaction, and metrics exposure.

## Render deployment

`render.yaml` declares:

- `evalops-api` as a Docker web service
- `evalops-dashboard` as a Docker web service
- A shared Dockerfile with separate start commands
- An inline worker enabled for the API service

Before deploying, configure:

- `EVALOPS_DATABASE_URL`
- `EVALOPS_BOOTSTRAP_ADMIN_KEY`
- `GEMINI_API_KEY` for Gemini judging
- `EVALOPS_API_URL` for the dashboard
- `EVALOPS_METRICS_TOKEN` if metrics should be protected

## Testing

Run the complete suite:

```bash
pytest -q
```

GitHub Actions runs:

1. `uv sync --extra dev`
2. `uv run pytest -v`
3. `evalops ci --golden sample/golden.json --target demo:v1 --baseline eval/baseline.json`

Tests cover models, CLI behavior, storage, metrics, retrieval, judges, calibration, gates, tracing, HTTP ingestion, monitoring, and demo targets.

## Judge calibration

Export item answers for human review:

```bash
uv run evalops labels-export --run RUN_ID --out labels.csv
```

The CSV contains `item_key`, `question`, `answer`, `evidence`, and a blank `label` column. Set `label` to `1` for a good answer or `0` for a bad one, then import:

```bash
uv run evalops labels-import --run RUN_ID --file labels.csv
uv run evalops calibrate --run RUN_ID
```

Use the resulting Cohen's kappa and agreement intervals to decide whether the judge is reliable enough to gate a metric:

- Kappa below `0.4`: do not trust it for gates
- Kappa `0.4–0.6`: trends only
- Kappa above `0.6`: potentially gate-worthy

## Built-in limits and implementation notes

- Retrieval result duplicate document IDs are collapsed before ranking metrics.
- Unanswerable items return `None` for retrieval metrics that have no relevant document.
- Invalid LLM-judge responses are stored as `None`, not as a numeric failure score.
- Dataset fingerprints prevent comparison across incompatible golden datasets.
- The demo is a deterministic teaching/test fixture, not a benchmark for real LLM performance.
- PostgreSQL and FastAPI/Streamlit-specific runtime paths are not all exercised by the repository's local test sandbox; the service and store behavior are covered independently.

## Contributing

1. Fork the repository and create a focused branch.
2. Run `pytest -q` before submitting changes.
3. Add or update tests for behavior changes.
4. If an evaluation rule or metric changes, update the baseline and explain the change deliberately.
5. Keep secrets out of commits and test fixtures.

## License

No license file is currently present in this repository. Add a license before publishing or redistributing the project under an explicit license.
