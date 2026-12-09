EvalOps: evaluation and observability for LLM apps

EvalOps (llm-evalops) is an end-to-end LLM Evaluation and Production Observability Platform designed to solve the hardest engineering problem in shipping AI systems: knowing whether a prompt, retrieval, or model change actually improved your application before merge, and detecting immediately if quality degrades in production.  

While standard software relies on deterministic unit tests (assert output == expected), LLM and RAG pipelines are probabilistic, noisy, and expensive to inspect manually. EvalOps acts as CI/CD + Datadog specifically built for LLM applications, answering three questions across the lifecycle of an AI system:

Before shipping ("Did my change break anything?"): Runs a versioned golden dataset against your app and statistically gates pull requests so regressions fail the build before reaching users.

During live traffic ("What is my app doing right now?"): Captures nested execution traces (retrieval, LLM calls, tool steps), token counts, latencies, and costs without slowing down or risking the host app.

Post-deployment ("Is production drifting or degrading?"): Continuously evaluates real user traffic in the background and fires alerts when quality drops, latency spikes, or input/output distributions shift.

 YOUR APP (any LLM app)                            EVALOPS
 ┌────────────────────┐   traces (HTTP, batched)   ┌──────────────────────────────────────────┐
 │  tracing SDK       │ ─────────────────────────► │  API (FastAPI)                           │
 │  - never blocks    │   Authorization: Bearer    │   - API keys (ingest / admin)            │
 │  - never crashes   │                            │   - rate limit, size limit, redaction    │
 │  - drops if busy   │                            └───────────┬──────────────────────────────┘
 └────────────────────┘                                        │ same SQL
                                                    ┌──────────▼──────────┐   ┌───────────────────┐
 ┌────────────────────┐   evaluation runs           │ Postgres (Supabase) │◄──┤ Worker (job queue)│
 │ CI (GitHub Actions)│ ──► evalops ci ──► gate ──► │  or SQLite (local)  │   │ - eval runs       │
 │ fails the PR when  │                             │  traces, spans,     │   │ - online scoring  │
 │ quality drops      │                             │  scores, datasets,  │   │ - alert rules     │
 └────────────────────┘                             │  runs, jobs, alerts │   │ - retention       │
                                                    └──────────▲──────────┘   └───────────────────┘
 ┌────────────────────┐        reads via API                   │
 │ Dashboard          │ ───────────────────────────────────────┘
 │ (Streamlit)        │
 └────────────────────┘


Datasets	Versioned and immutable. Identical content returns the same version; any edit creates version N+1 with a new fingerprint.

Retrieval metrics	recall@k, precision@k, hit rate, MRR, nDCG@k, context precision. Duplicate chunks from one document are collapsed first. Unanswerable questions return None ("not applicable"), never a fake 0 or 1.

Answer metrics	Lexical faithfulness, answer relevance, keyword coverage, citation rate and validity, refusal accuracy, exact match, token F1, JSON validity. Cheap, deterministic, no model.

LLM-as-judge	Written rubrics, reasoning before score, median over N samples with an agreement flag, invalid replies become None, pairwise comparison with position swapping.

Judge safety	Graded text is fenced as data and closing tags inside it are defused, so an answer cannot close the block and issue instructions to the judge.

Judge calibration	Cohen's kappa and Wilson-interval agreement against human labels, with a verdict (DO NOT TRUST below 0.4, trends-only to 0.6, gate-worthy above).

Statistics	Seeded bootstrap CIs, paired bootstrap on per-item differences, Wilson intervals, minimum detectable effect.

Regression gate	Hard limit, soft limit that requires the CI to exclude zero, absolute floors, latency and cost rules, error-rate check. Refuses to compare runs on different dataset fingerprints.

Failure attribution	Every result is diagnosed: target_error, should_have_refused, retrieval_miss, wrong_refusal, unfaithful, incomplete_answer, ok, in an order that avoids blaming the generator for a retrieval miss.

Tracing SDK	Context-var based spans, background batching, bounded queue, drop-and-count under backpressure, retries only on 5xx/429. Application exceptions pass through untouched.

Online evaluation	Cheap metrics on every unscored trace; judge on a deterministic hash sample under a per-hour budget.

Monitoring	Error rate, latency ratio and absolute ceiling, cost per hour, score drops, refusal spikes, PSI drift, and a no-traffic dead-man's-switch. Minimum sample size and cooldown on every rule.

Multi-tenancy	Every query filters on project_id. Upserts carry a tenant guard so project B cannot overwrite project A's row by reusing an id.

Job queue	In the database. Atomic claim, stale-job recovery, bounded retries.
Privacy	Emails, phones, Luhn-valid card numbers, API keys, JWTs and bearer tokens are redacted before anything is written. Payloads are truncated. Retention purge runs on a schedule.

Security	Keys stored as SHA-256 hashes, two roles (ingest, admin), token-bucket rate limit, body size limit, SSRF allow-list for HTTP targets, RLS plus REVOKE on every Supabase table.

The repo includes a small offline RAG (BM25 plus an extractive "model") with deliberate regressions so the gate can be seen working. Dataset: 42 questions over 10 invented documents, 5 intentionally unanswerable.

demo:v1 (baseline)	pass	
demo:v4-more-context	pass	harmless change; no false alarm
demo:v2-over-refusal	fail	refusal_accuracy 0.643, below the 0.85 floor; keyword rate dropped 0.297
demo:v3-bad-query	fail	MRR dropped 0.167, past the 0.10 hard limit

The v3 case is the most useful one. Its recall dropped 0.081 with a 95% interval of [-0.189, +0.000], so the gate correctly calls it a noisy drop rather than a proven regression. Only MRR, which is more sensitive, crossed the line. With 42 questions the minimum detectable effect is roughly 0.13 at a standard deviation of 0.3, so small regressions are invisible at this size. A 40-question set guards against disasters; guarding against subtle decay takes a few hundred.

These numbers describe a toy system. They show that the machinery behaves as designed, not how any real application performs.

Quick start (offline, no API key)
bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q                          # 127 tests

evalops demo                       # nine-section tour with real output

Run the CI gate the way a pipeline does:

bash
evalops ci --golden sample/golden.json --target demo:v1 \
           --baseline eval/baseline.json --write-baseline     # once, on a known-good version

evalops ci --golden sample/golden.json --target demo:v3-bad-query \
           --baseline eval/baseline.json                      # exit code 1

evalops ci uses a throwaway in-memory database and a baseline file committed to the repo, so it needs no server. Exit code 0 means pass, 1 means regression. It prints a markdown report suitable for a PR comment.

Evaluate your own app

Any HTTP service that accepts {"question": "..."} and returns the following can be a target:

json
{"answer": "...", "contexts": [{"doc_id": "x.md", "text": "..."}], "model": "...", "tokens_in": 12, "tokens_out": 30}

Host names must be listed in EVALOPS_ALLOWED_TARGET_HOSTS (see Security notes).

Instrument an app
python
from evalops.tracing import Tracer, HttpSink

tracer = Tracer(HttpSink("https://YOUR-API", api_key="ek_..."), env="prod", release="v7")

with tracer.trace("chat", user_id="u1", input=question) as t:
    with tracer.span("retrieve", kind="retrieval") as s:
        passages = search(question)
        s.set(output=passages)               # [{"doc_id": ..., "text": ...}]
    with tracer.span("generate", kind="llm", model="gemini-3.5-flash-lite") as s:
        answer = call_llm(question, passages)
        s.set(output=answer, tokens_in=812, tokens_out=140)
    t.set(output=answer)
CLI
Command	Purpose
evalops ci	The pipeline command. Compares against a committed baseline file; exit 1 on regression.
evalops dataset-load	Load a golden set as a versioned dataset.
evalops eval	Run an evaluation now, in-process.
evalops gate	Compare two stored runs.
evalops labels-export / labels-import	CSV round trip for human labelling.
evalops calibrate	Judge agreement and kappa against your labels.
evalops monitor	Score new traces and evaluate alert rules now.
evalops purge	Apply retention.
evalops worker / serve	Run the job worker or the API.
evalops key create	Create an ingest or admin key (shown once).
evalops init-db / migration	Create tables, or print the Postgres migration SQL.
evalops demo	Offline tour.

API

Every route requires a key except /healthz, /readyz and /metrics (which takes an optional token). Anything that reads data or changes configuration needs an admin key; an ingest key can only call POST /v1/ingest. A test parses api.py and fails if someone adds an unprotected route.

Endpoint	Notes
POST /v1/ingest	Batched traces; per-trace accept/reject; rate limited
GET /v1/traces, /v1/traces/{id}	Filterable list; detail with spans and scores
POST /v1/datasets, GET /v1/datasets	Versioned, immutable
POST /v1/eval-runs	Queues a job, returns immediately
GET /v1/eval-runs/{id}/compare/{baseline}	Gate report, ?format=markdown for PR comments
POST /v1/labels, GET /v1/eval-runs/{id}/calibration	Human labels and judge calibration
GET /v1/overview, /v1/alerts, POST /v1/monitor/run	Monitoring
POST/GET/DELETE /v1/keys	Key management
GET /healthz, /readyz, /metrics	Liveness, database readiness, Prometheus counters

Stack

Python 3.10+, FastAPI, Streamlit, pydantic, numpy, click, psycopg 3 with pooling, SQLite, Docker, Supabase Postgres, Render, GitHub Actions. google-genai for the real judge.