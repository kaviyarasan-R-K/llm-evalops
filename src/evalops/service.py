"""The platform's brain. The HTTP layer, the CLI, the worker and the tests all call THESE methods,
so the behaviour is written (and tested) once. Nothing here knows about FastAPI.
"""
import ipaddress
import time
from urllib.parse import urlparse

from .callibration import calibrate
from .gate import DEFAULT_OPS, DEFAULT_RULES, compare, summarize
from .metrics.judge import Judge, judge_model_from_settings
from .model import DatasetIn, EvalRunIn, IngestBatch
from .monitor import AlertConfig, run_monitor
from .online import run_online_eval
from .pricing import cost_usd
from .redact import redact_obj, redact_text, to_stored
from .runner import default_metrics, diagnosis_counts, run_items
from .store import IdConflict
from .targets import build_target
from .util import jdump, new_id


class TargetNotAllowed(Exception):
    pass


def check_target_allowed(spec: str, allowed_hosts_csv: str) -> None:
    """Server-side request forgery guard. An admin key lets someone make THIS SERVER call a URL of their
    choice, so http targets must be on an explicit allow-list, and cloud metadata / link-local addresses
    are refused even if listed. demo: targets are always fine."""
    if spec.startswith("demo:"):
        return
    parsed = urlparse(spec)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise TargetNotAllowed("target must be demo:<variant> or an http(s) URL")
    host = parsed.hostname.lower()
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise TargetNotAllowed("link-local / metadata addresses are never allowed")
    except ValueError:
        pass                                           # a hostname, not an IP literal
    allowed = {h.strip().lower() for h in allowed_hosts_csv.split(",") if h.strip()}
    if host not in allowed:
        raise TargetNotAllowed(f"host '{host}' is not in EVALOPS_ALLOWED_TARGET_HOSTS")


def golden_to_items(golden: list[dict]) -> list[dict]:
    """The golden.json shape -> dataset items."""
    return [{"id": g["id"], "question": g["question"], "answerable": g.get("answerable", True),
             "expected_docs": g.get("expected_docs", []), "keywords": g.get("keywords", []),
             "expected_output": g.get("expected_output"), "tags": g.get("tags", [])} for g in golden]


class EvalOpsService:
    def __init__(self, store, settings, judge_model=None, clock=time.time):
        self.store, self.settings, self.clock = store, settings, clock
        self._judge_model = judge_model

    # ------------------------------------------------------------------ ingestion
    def ingest(self, project_id: str, payload) -> dict:
        batch = payload if isinstance(payload, IngestBatch) else IngestBatch.model_validate(payload)
        if len(batch.traces) > self.settings.max_batch_traces:
            raise ValueError(f"at most {self.settings.max_batch_traces} traces per request")
        accepted, rejected = 0, []
        for i, trace in enumerate(batch.traces):
            try:
                row, spans = self._rows(project_id, trace)
                self.store.upsert_trace(row, spans)
                accepted += 1
            except IdConflict:
                rejected.append({"index": i, "reason": "id_conflict"})
            except ValueError as exc:
                rejected.append({"index": i, "reason": str(exc)})
        return {"accepted": accepted, "rejected": rejected}

    def _rows(self, project_id, t):
        cfg = self.settings
        if len(t.spans) > cfg.max_spans_per_trace:
            raise ValueError(f"too many spans (max {cfg.max_spans_per_trace})")
        if t.end_ts < t.start_ts:
            raise ValueError("end_ts is before start_ts")
        if t.start_ts > self.clock() + 86400:
            raise ValueError("start_ts is more than a day in the future")
        tid = t.id or new_id()
        span_rows, tin, tout, costs = [], 0, 0, []
        for s in t.spans:
            cost = s.cost_usd if s.cost_usd is not None else cost_usd(s.model, s.tokens_in, s.tokens_out)
            tin, tout = tin + s.tokens_in, tout + s.tokens_out
            if cost is not None:
                costs.append(cost)
            span_rows.append({
                "id": s.id or new_id(), "trace_id": tid, "project_id": project_id, "parent_id": s.parent_id,
                "kind": s.kind, "name": s.name,
                "input_json": to_stored(s.input, cfg.max_payload_chars, cfg.redact_pii),
                "output_json": to_stored(s.output, cfg.max_payload_chars, cfg.redact_pii),
                "start_ts": s.start_ts, "latency_ms": max(0.0, (s.end_ts - s.start_ts) * 1000.0), "model": s.model,
                "tokens_in": s.tokens_in, "tokens_out": s.tokens_out, "cost_usd": cost, "status": s.status,
                "error": redact_text(s.error) if (s.error and cfg.redact_pii) else s.error,
                "metadata": to_stored(s.metadata, cfg.max_payload_chars, cfg.redact_pii) or "{}"})
        row = {
            "id": tid, "project_id": project_id, "name": t.name,
            "user_id": t.user_id, "session_id": t.session_id, "env": t.env, "release_tag": t.release,
            "input_json": to_stored(t.input, cfg.max_payload_chars, cfg.redact_pii),
            "output_json": to_stored(t.output, cfg.max_payload_chars, cfg.redact_pii),
            "status": t.status, "error": redact_text(t.error) if (t.error and cfg.redact_pii) else t.error,
            "start_ts": t.start_ts, "latency_ms": max(0.0, (t.end_ts - t.start_ts) * 1000.0),
            "tokens_in": tin, "tokens_out": tout, "cost_usd": (sum(costs) if costs else None),
            "tags": jdump(redact_obj(t.tags) if cfg.redact_pii else t.tags),
            "metadata": to_stored(t.metadata, cfg.max_payload_chars, cfg.redact_pii) or "{}",
            "created_at": self.clock()}
        return row, span_rows

    # ------------------------------------------------------------------ datasets and runs
    def create_dataset(self, project_id: str, payload) -> dict:
        ds = payload if isinstance(payload, DatasetIn) else DatasetIn.model_validate(payload)
        items = [i.model_dump() for i in ds.items]
        return self.store.create_dataset(project_id, ds.name, ds.description, items)

    def submit_eval_run(self, project_id: str, payload) -> dict:
        req = payload if isinstance(payload, EvalRunIn) else EvalRunIn.model_validate(payload)
        check_target_allowed(req.target, self.settings.allowed_target_hosts)
        dataset = self.store.get_dataset(project_id, name=req.dataset)
        if dataset is None:
            raise LookupError(f"dataset '{req.dataset}' not found")
        run_id = self.store.create_run(project_id, dataset["id"], req.target, req.name, req.release,
                                       {"judge": req.judge, "concurrency": req.concurrency,
                                        "baseline_run_id": req.baseline_run_id})
        job_id = self.store.enqueue_job(project_id, "eval_run", {"run_id": run_id})
        return {"run_id": run_id, "job_id": job_id, "dataset_version": dataset["version"]}

    def execute_eval_run(self, project_id: str, run_id: str) -> dict:
        """Called by the worker. Any failure marks the run 'failed' with the reason (never leaves it 'running')."""
        run = self.store.get_run(project_id, run_id)
        if run is None:
            raise LookupError(f"run {run_id} not found")
        try:
            check_target_allowed(run["target"], self.settings.allowed_target_hosts)
            self.store.set_run_status(run_id, "running")
            items = self.store.get_dataset_items(run["dataset_id"])
            headers = {"Authorization": f"Bearer {self.settings.target_bearer}"} if self.settings.target_bearer else None
            target = build_target(run["target"], self.settings.demo_docs_dir, headers)
            judges = self._judges() if run["config"].get("judge") else {}
            results = run_items(items, target, default_metrics(4, judges),
                                concurrency=int(run["config"].get("concurrency", 4)))
            self.store.add_results(run_id, results)
            summary = summarize(results)
            summary["diagnosis"] = diagnosis_counts(results)
            self.store.finish_run(run_id, "done", summary)
            return summary
        except Exception as exc:                            # noqa: BLE001
            self.store.finish_run(run_id, "failed", error=f"{type(exc).__name__}: {exc}"[:1000])
            raise

    def _judges(self) -> dict:
        model = self._judge_model or judge_model_from_settings(self.settings)
        n = self.settings.judge_samples
        return {"judge_faithfulness": Judge(model, "faithfulness", samples=n),
                "judge_helpfulness": Judge(model, "helpfulness", samples=n)}

    def compare_runs(self, project_id: str, candidate_id: str, baseline_id: str, rules=None, ops_rules=None) -> dict:
        cand, base = self.store.get_run(project_id, candidate_id), self.store.get_run(project_id, baseline_id)
        if cand is None or base is None:
            raise LookupError("run not found")
        for r in (cand, base):
            if r["status"] != "done":
                raise ValueError(f"run {r['id']} is '{r['status']}', not 'done'")
        c_res, b_res = self.store.get_results(candidate_id), self.store.get_results(baseline_id)
        report = compare(c_res, b_res, rules or DEFAULT_RULES, ops_rules or DEFAULT_OPS,
                         cand["dataset_fingerprint"], base["dataset_fingerprint"])
        questions = {i["id"]: i["question"] for i in self.store.get_dataset_items(cand["dataset_id"])}
        report["candidate_run"] = {k: cand[k] for k in ("id", "name", "target", "dataset_name", "dataset_version")}
        report["baseline_run"] = {k: base[k] for k in ("id", "name", "target", "dataset_name", "dataset_version")}
        report["diagnosis"] = diagnosis_counts(c_res)
        report["worst_items"] = [{"item": r["item_key"], "question": questions.get(r["item_key"], ""),
                                  "diagnosis": r["diagnosis"], "answer": (r["answer"] or "")[:200]}
                                 for r in c_res if r["diagnosis"] != "ok"][:15]
        return report

    # ------------------------------------------------------------------ human labels and judge calibration
    def add_human_label(self, project_id: str, run_id: str, item_key: str, name: str, value: float) -> None:
        if value not in (0, 1, 0.0, 1.0):
            raise ValueError("human labels are 0 (bad) or 1 (good)")
        self.store.add_score(project_id, "result", item_key, name, float(value), "human", run_id=run_id)

    def calibration(self, project_id: str, run_id: str, judge_metric: str = "judge_faithfulness",
                    label_name: str = "faithfulness") -> dict:
        labels = {r["target_id"]: r["value"] for r in self.store.human_labels_for_run(project_id, run_id, label_name)}
        pairs = []
        for r in self.store.get_results(run_id):
            judged = r["metrics"].get(judge_metric)
            if r["item_key"] in labels and judged is not None:
                pairs.append({"human": labels[r["item_key"]], "judge": judged})
        report = calibrate(pairs)
        report["pairs_used"] = len(pairs)
        return report

    # ------------------------------------------------------------------ online evaluation, monitoring, retention
    def online_eval(self, project_id: str) -> dict:
        judge = Judge(self._judge_model or judge_model_from_settings(self.settings), "faithfulness",
                      samples=self.settings.judge_samples) if self.settings.online_judge_budget_per_hour > 0 else None
        return run_online_eval(self.store, project_id, self.settings, judge, now=self.clock())

    def monitor(self, project_id: str, cfg: AlertConfig | None = None, persist: bool = True) -> dict:
        return run_monitor(self.store, project_id, self.clock(), cfg=cfg, persist=persist)

    def purge(self, project_id: str) -> int:
        return self.store.purge_traces(project_id, self.clock() - self.settings.retention_days * 86400.0)

    def overview(self, project_id: str, hours: float = 24.0) -> dict:
        """Everything the dashboard's first page shows."""
        from .monitor import collect_window

        now = self.clock()
        win = collect_window(self.store, project_id, now - hours * 3600.0, now, AlertConfig().tracked_scores, env=None)
        win.pop("latencies", None)
        win.pop("score_values", None)
        return win
