"""The HTTP API (FastAPI). NOT RUN by the author: FastAPI is not installed in the build sandbox.

What IS tested: every behaviour behind these handlers lives in service.py / store / auth, which have tests.
The handlers here are deliberately thin (check the key, call one service method, translate errors to HTTP
status codes), so there is little left that only a running server could reveal. What is NOT verified:
the FastAPI wiring itself (imports, dependency injection, lifespan). Run `uvicorn` and open /docs to check.
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .auth import IngestLimiter, RateLimited, authenticate, bootstrap, generate_key
from .config import Settings
from .model import DatasetIn, EvalRunIn, IngestBatch, Principal, PromptIn, ScoreIn
from .prom import Metrics
from .report import gate_markdown
from .service import EvalOpsService, TargetNotAllowed
from .store import open_store
from .worker import start_inline


class LabelIn(BaseModel):
    run_id: str
    item_key: str
    name: str = Field(default="faithfulness", max_length=100)
    value: float


class KeyIn(BaseModel):
    role: str = Field(pattern="^(ingest|admin)$")
    label: str = Field(default="", max_length=100)


def create_app(settings: Settings | None = None, store=None, service: EvalOpsService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or (service.store if service else open_store(settings))
    store.init_schema()
    bootstrap(store, settings.bootstrap_admin_key)
    service = service or EvalOpsService(store, settings)
    limiter = IngestLimiter(settings.ingest_burst, settings.ingest_per_sec)
    metrics = Metrics()
    handles: dict = {}

    @asynccontextmanager
    async def lifespan(app):
        if settings.inline_worker:
            handles["thread"], handles["stop"] = start_inline(service)
        yield
        if "stop" in handles:
            handles["stop"].set()
        store.close()

    app = FastAPI(title="EvalOps", version=__version__, lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_body_bytes:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    # ---- error translation: service exceptions -> honest HTTP status codes
    @app.exception_handler(LookupError)
    async def _not_found(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    async def _bad(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(TargetNotAllowed)
    async def _forbidden_target(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=403)

    # ---- authentication
    def principal(authorization: str | None = Header(default=None)) -> Principal:
        p = authenticate(store, authorization)
        if p is None:
            raise HTTPException(401, "invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})
        return p

    def admin(p: Principal = Depends(principal)) -> Principal:
        if p.role != "admin":
            raise HTTPException(403, "this endpoint needs an admin key")
        return p

    # ---- health (no auth: load balancers call these)
    @app.get("/healthz")
    def healthz():
        return {"ok": True, "version": __version__}

    @app.get("/readyz")
    def readyz(response: Response):
        ok = store.ping()
        if not ok:
            response.status_code = 503
        return {"ready": ok, "database": store.dialect}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus(authorization: str | None = Header(default=None)):
        if settings.metrics_token and authorization != f"Bearer {settings.metrics_token}":
            raise HTTPException(401, "metrics token required")
        return metrics.render()

    # ---- ingestion (ingest OR admin keys)
    @app.post("/v1/ingest", status_code=202)
    def ingest(batch: IngestBatch, response: Response, p: Principal = Depends(principal)):
        try:
            limiter.check(p.key_id)
        except RateLimited as exc:
            metrics.inc("evalops_ingest_rate_limited_total")
            raise HTTPException(429, "rate limited", headers={"Retry-After": str(int(exc.retry_after) + 1)})
        result = service.ingest(p.project_id, batch)
        metrics.inc("evalops_traces_accepted_total", result["accepted"])
        metrics.inc("evalops_traces_rejected_total", len(result["rejected"]))
        return result

    # ---- reading traces
    @app.get("/v1/traces")
    def traces(p: Principal = Depends(admin), since: float | None = None, until: float | None = None,
               status: str | None = None, name: str | None = None, env: str | None = None,
               user_id: str | None = None, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
        return store.list_traces(p.project_id, since, until, status, name, env, user_id, limit, offset)

    @app.get("/v1/traces/{trace_id}")
    def trace(trace_id: str, p: Principal = Depends(admin)):
        t = store.get_trace(p.project_id, trace_id)
        if t is None:
            raise HTTPException(404, "trace not found")
        return t

    @app.post("/v1/scores", status_code=201)
    def add_score(score: ScoreIn, p: Principal = Depends(admin)):
        if score.target_type == "trace" and store.get_trace(p.project_id, score.target_id) is None:
            raise HTTPException(404, "trace not found")
        return {"id": store.add_score(p.project_id, score.target_type, score.target_id, score.name, score.value,
                                      score.source, score.comment)}

    # ---- datasets and evaluation runs
    @app.post("/v1/datasets", status_code=201)
    def create_dataset(ds: DatasetIn, p: Principal = Depends(admin)):
        return service.create_dataset(p.project_id, ds)

    @app.get("/v1/datasets")
    def datasets(p: Principal = Depends(admin)):
        return store.list_datasets(p.project_id)

    @app.post("/v1/eval-runs", status_code=202)
    def submit_run(req: EvalRunIn, p: Principal = Depends(admin)):
        return service.submit_eval_run(p.project_id, req)

    @app.get("/v1/eval-runs")
    def runs(p: Principal = Depends(admin), limit: int = Query(50, ge=1, le=200)):
        return store.list_runs(p.project_id, limit)

    @app.get("/v1/eval-runs/{run_id}")
    def run(run_id: str, p: Principal = Depends(admin), results: bool = False):
        r = store.get_run(p.project_id, run_id)
        if r is None:
            raise HTTPException(404, "run not found")
        if results:
            r["results"] = store.get_results(run_id)
        return r

    @app.get("/v1/eval-runs/{run_id}/compare/{baseline_id}")
    def compare(run_id: str, baseline_id: str, p: Principal = Depends(admin), format: str = "json"):
        report = service.compare_runs(p.project_id, run_id, baseline_id)
        if format == "markdown":
            return PlainTextResponse(gate_markdown(report), media_type="text/markdown")
        return report

    @app.get("/v1/jobs/{job_id}")
    def job(job_id: str, p: Principal = Depends(admin)):
        j = store.get_job(p.project_id, job_id)
        if j is None:
            raise HTTPException(404, "job not found")
        return j

    # ---- human labels and judge calibration
    @app.post("/v1/labels", status_code=201)
    def label(body: LabelIn, p: Principal = Depends(admin)):
        service.add_human_label(p.project_id, body.run_id, body.item_key, body.name, body.value)
        return {"ok": True}

    @app.get("/v1/eval-runs/{run_id}/calibration")
    def calibration(run_id: str, p: Principal = Depends(admin), judge_metric: str = "judge_faithfulness",
                    label_name: str = "faithfulness"):
        return service.calibration(p.project_id, run_id, judge_metric, label_name)

    # ---- prompts registry
    @app.post("/v1/prompts", status_code=201)
    def save_prompt(body: PromptIn, p: Principal = Depends(admin)):
        return {"version": store.save_prompt(p.project_id, body.name, body.template, body.label)}

    @app.get("/v1/prompts")
    def prompts(p: Principal = Depends(admin)):
        return store.list_prompts(p.project_id)

    @app.get("/v1/prompts/{name}")
    def prompt(name: str, p: Principal = Depends(principal), version: int | None = None, label: str | None = None):
        row = store.get_prompt(p.project_id, name, version, label)
        if row is None:
            raise HTTPException(404, "prompt not found")
        return row

    # ---- monitoring
    @app.get("/v1/overview")
    def overview(p: Principal = Depends(admin), hours: float = Query(24.0, gt=0, le=720)):
        return service.overview(p.project_id, hours)

    @app.get("/v1/alerts")
    def alerts(p: Principal = Depends(admin), limit: int = Query(50, ge=1, le=500)):
        return store.recent_alerts(p.project_id, limit)

    @app.post("/v1/monitor/run")
    def monitor_now(p: Principal = Depends(admin)):
        result = service.monitor(p.project_id)
        return {"fired": [a.__dict__ for a in result["fired"]], "current": result["current"]}

    # ---- keys
    @app.post("/v1/keys", status_code=201)
    def create_key(body: KeyIn, p: Principal = Depends(admin)):
        plain, prefix, digest = generate_key()
        kid = store.add_api_key(p.project_id, digest, prefix, body.role, body.label)
        return {"id": kid, "key": plain, "note": "shown once; store it now"}

    @app.get("/v1/keys")
    def keys(p: Principal = Depends(admin)):
        return store.list_api_keys(p.project_id)

    @app.delete("/v1/keys/{key_id}")
    def revoke(key_id: str, p: Principal = Depends(admin)):
        if key_id == p.key_id:
            raise HTTPException(400, "cannot revoke the key you are using")
        if not store.revoke_api_key(p.project_id, key_id):
            raise HTTPException(404, "key not found")
        return {"revoked": key_id}

    return app


def app_factory() -> FastAPI:
    """uvicorn evalops.api:app_factory --factory"""
    return create_app()
