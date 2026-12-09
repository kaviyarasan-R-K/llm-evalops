<div align="center">

# EvalOps

### Evaluation and Observability for LLM Applications

**Ship AI systems with confidence — evaluate before release, observe in production, and detect regressions automatically.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-success.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)

</div>

---

## 📖 Overview

**EvalOps** is an end-to-end evaluation and production observability platform for LLM and RAG applications.

Standard software testing works with deterministic outputs:

```text
assert output == expected
```

LLM systems are probabilistic, noisy, and expensive to inspect manually. EvalOps provides the missing infrastructure:

- **Before shipping** — Detect regressions before they reach users
- **During live traffic** — Trace retrieval, model calls, tools, latency, tokens, and cost
- **After deployment** — Detect quality drift, latency spikes, and abnormal traffic patterns

## 🎯 What EvalOps Does

| Stage | Question | EvalOps Solution |
|---|---|---|
| Pre-release | *Did my change break anything?* | Runs versioned golden datasets and statistically gates pull requests |
| Live traffic | *What is my application doing right now?* | Captures nested traces, spans, token counts, latency, and cost |
| Post-deployment | *Is production degrading or drifting?* | Evaluates live traffic and fires alerts when quality declines |

## 🏗️ Architecture

```text
┌────────────────────┐   Batched traces          ┌─────────────────────────┐
│  Tracing SDK       │ ────────────────────────► │  FastAPI                │
│                    │   Authorization: Bearer   │  - API keys             │
│  • Never blocks    │                           │  - Rate limiting        │
│  • Never crashes   │                           │  - Size limits          │
│  • Drops under load│                           │  - Redaction            │
└────────────────────┘                           └────────────┬────────────┘
                                                               │ Shared SQL
                                                               ▼
┌────────────────────┐   Evaluation runs         ┌────────────┴────────────┐
│  GitHub Actions    │ ──► evalops ci ──► gate   │  Postgres / SQLite      │
│                    │                           │                         │
│  • Fails the PR    │                           │  Traces, spans, scores  │
│  • Blocks regressions                           │  Datasets, runs, jobs   │
└────────────────────┘                           │  Alerts, configurations │
                                                 └───────────┬─────────────┘
                                                             │
                                                 ┌───────────▼─────────────┐
                                                 │  Worker                 │
                                                 │  • Evaluation runs      │
                                                 │  • Online scoring       │
                                                 │  • Alert rules          │
                                                 │  • Retention            │
                                                 └───────────┬─────────────┘
                                                             │
                                                             ▼
                                                 ┌─────────────────────────┐
                                                 │  Streamlit Dashboard    │
                                                 │  • Trace explorer       │
                                                 │  • Metrics and alerts   │
                                                 │  • Evaluation reports   │
                                                 └─────────────────────────┘
```

## ✨ Core Capabilities

### 📦 Versioned Datasets

- Datasets are immutable and versioned
- Identical content returns the same version
- Any edit creates `N+1` with a new fingerprint
- Dataset fingerprints prevent incompatible run comparisons

### 🔍 Retrieval Metrics

EvalOps supports `Recall@k`, `Precision@k`, hit rate, MRR, `nDCG@k`, and context precision. Duplicate chunks from one document are collapsed before scoring.

> [!NOTE]
> Unanswerable questions return `None` for retrieval metrics rather than zero, avoiding misleading penalties.

### ✅ Deterministic Answer Metrics

Lightweight metrics are calculated without model usage:

- Lexical faithfulness and answer relevance
- Keyword coverage
- Citation rate and validity
- Refusal accuracy
- Exact match and token F1
- JSON validity

### ⚖️ LLM-as-Judge

- Written rubrics and reasoning before the final score
- Median score across `N` samples
- Agreement and invalid-response flags
- Invalid replies become `None`
- Pairwise comparison with position swapping

> [!IMPORTANT]
> Graded text is fenced as data, and closing tags inside it are defused. This prevents answer content from issuing instructions to the judge.

### 🎯 Judge Calibration

EvalOps measures agreement against human labels using Cohen's kappa and Wilson-interval agreement.

| Kappa | Interpretation |
|---:|---|
| Below `0.4` | **DO NOT TRUST** |
| `0.4–0.6` | Trends only |
| Above `0.6` | Gate-worthy |

### 📊 Statistical Analysis and Regression Gates

- Seeded bootstrap confidence intervals
- Paired bootstrap on per-item differences
- Wilson intervals and minimum detectable effect
- Hard limits, soft limits, and absolute quality floors
- Latency, cost, and error-rate rules
- Comparisons blocked for different dataset fingerprints

### 🧭 Failure Attribution

Each result is diagnosed as `target_error`, `should_have_refused`, `retrieval_miss`, `wrong_refusal`, `unfaithful`, `incomplete_answer`, or `ok`. The attribution order avoids blaming the generator for a retrieval miss.

## 🔭 Tracing SDK

The tracing SDK is designed for production safety:

- Context-variable-based spans
- Background batching and a bounded queue
- Drop-and-count behavior under backpressure
- Retries only for `5xx` and `429` responses
- Application exceptions pass through untouched

```python
from evalops.tracing import Tracer, HttpSink

tracer = Tracer(
    HttpSink("https://YOUR-API", api_key="ek_..."),
    env="prod",
    release="v7",
)

with tracer.trace("chat", user_id="u1", input=question) as trace:
    with tracer.span("retrieve", kind="retrieval") as span:
        passages = search(question)
        span.set(output=passages)  # [{"doc_id": "...", "text": "..."}]

    with tracer.span("generate", kind="llm", model="gemini-3.5-flash-lite") as span:
        answer = call_llm(question, passages)
        span.set(output=answer, tokens_in=812, tokens_out=140)

    trace.set(output=answer)
```

## 📡 Online Evaluation and Monitoring

Cheap metrics are calculated for every unscored trace. An LLM judge runs on a deterministic hash sample under a per-hour budget.

Monitored signals include error rate, latency ratio and absolute ceiling, cost per hour, score drops, refusal spikes, PSI drift, and a no-traffic dead-man's-switch. Every rule supports minimum sample size and cooldown settings.

## 🛡️ Security and Privacy

### Privacy

Emails, phone numbers, Luhn-valid card numbers, API keys, JWTs, and bearer tokens are redacted before data is written. Payloads are truncated, and retention purging runs on a schedule.

### Security

- API keys stored as SHA-256 hashes
- `ingest` and `admin` roles
- Token-bucket rate limiting and request body size limits
- SSRF allow-list for HTTP targets
- RLS plus `REVOKE` on every Supabase table
- Queries filter on `project_id`; upserts include tenant guards

## 🧰 Job Queue

The database-backed queue provides atomic claim, stale-job recovery, and bounded retries.

## 🧪 Demo Environment

The repository includes an offline RAG system using BM25 and an extractive “model,” with deliberate regressions to demonstrate the gate.

- 42 questions across 10 invented documents
- 5 intentionally unanswerable questions

### Demo Results

| Target | Result | Summary |
|---|---|---|
| `demo:v1` | ✅ Pass | Baseline |
| `demo:v4-more-context` | ✅ Pass | Harmless change; no false alarm |
| `demo:v2-over-refusal` | ❌ Fail | Refusal accuracy `0.643`, below the `0.85` floor; keyword rate dropped `0.297` |
| `demo:v3-bad-query` | ❌ Fail | MRR dropped `0.167`, past the `0.10` hard limit |

The `v3` case is useful because recall dropped `0.081` with a 95% interval of `[-0.189, +0.000]`. The gate correctly treats recall as a noisy drop, while MRR crosses the hard limit. With 42 questions, subtle regressions may require a larger dataset to detect.

> [!WARNING]
> These numbers describe a toy system. They demonstrate that the machinery behaves as designed, not how any real application performs.

## 🚀 Quick Start

Run locally without an API key:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q  # 127 tests

evalops demo  # Nine-section tour with real output
```

## 🚦 Run the CI Gate

Write a baseline once from a known-good version:

```bash
evalops ci --golden sample/golden.json --target demo:v1 \
  --baseline eval/baseline.json --write-baseline
```

Then test a version with a deliberate regression:

```bash
evalops ci --golden sample/golden.json --target demo:v3-bad-query \
  --baseline eval/baseline.json
```

`evalops ci` uses a throwaway in-memory database and a baseline file committed to the repository, so it needs no server. Exit code `0` means pass; `1` means regression. It prints a Markdown report suitable for a PR comment.

## 🌐 Evaluate Your Own App

Any HTTP service that accepts `{"question": "..."}` and returns a response like this can be a target:

```json
{
  "answer": "...",
  "contexts": [{"doc_id": "x.md", "text": "..."}],
  "model": "...",
  "tokens_in": 12,
  "tokens_out": 30
}
```

Host names must be listed in `EVALOPS_ALLOWED_TARGET_HOSTS` (see Security notes).

## 💻 CLI Reference

| Command | Purpose |
|---|---|
| `evalops ci` | Compare against a committed baseline; exit `1` on regression |
| `evalops dataset-load` | Load a golden set as a versioned dataset |
| `evalops eval` | Run an evaluation in-process |
| `evalops gate` | Compare two stored runs |
| `evalops labels-export` / `labels-import` | CSV round trip for human labelling |
| `evalops calibrate` | Measure judge agreement and kappa against labels |
| `evalops monitor` | Score traces and evaluate alert rules now |
| `evalops purge` | Apply retention policies |
| `evalops worker` / `serve` | Run the job worker or API |
| `evalops key create` | Create an ingest or admin key (shown once) |
| `evalops init-db` / `migration` | Create tables or print Postgres migration SQL |
| `evalops demo` | Run the offline tour |

## 🔌 API Reference

Every route requires a key except `/healthz`, `/readyz`, and `/metrics` (which accepts an optional token). Routes that read data or change configuration require an admin key; an ingest key can only call `POST /v1/ingest`.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/ingest` | Batched traces; per-trace accept/reject; rate limited |
| `GET` | `/v1/traces`, `/v1/traces/{id}` | Filterable list and trace detail with spans and scores |
| `POST` / `GET` | `/v1/datasets` | Create and list versioned, immutable datasets |
| `POST` | `/v1/eval-runs` | Queue an evaluation job and return immediately |
| `GET` | `/v1/eval-runs/{id}/compare/{baseline}` | Gate report; `?format=markdown` for PR comments |
| `POST` / `GET` | `/v1/labels`, `/v1/eval-runs/{id}/calibration` | Human labels and judge calibration |
| `GET` | `/v1/overview`, `/v1/alerts` | Monitoring overview and alerts |
| `POST` | `/v1/monitor/run` | Run monitoring |
| `POST` / `GET` / `DELETE` | `/v1/keys` | Key management |
| `GET` | `/healthz`, `/readyz`, `/metrics` | Liveness, database readiness, and Prometheus counters |

## 🧱 Technology Stack

Python 3.10+, FastAPI, Streamlit, Pydantic, NumPy, Click, psycopg 3 with pooling, SQLite, Docker, Supabase Postgres, Render, GitHub Actions, and `google-genai` for the real judge.

---

<div align="center">

### Evaluate. Observe. Gate. Improve.

</div>
