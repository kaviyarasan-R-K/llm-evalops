import json
from pathlib import Path

import pytest

from evalops.config import Settings
from evalops.metrics.judge import HeuristicJudgeModel
from evalops.model import DatasetIn
from evalops.monitor import AlertConfig, evaluate_alerts, run_monitor, window_stats
from evalops.online import contexts_from_spans, evaluate_trace, run_online_eval, sampled
from evalops.report import gate_markdown
from evalops.service import EvalOpsService, TargetNotAllowed, check_target_allowed, golden_to_items
from evalops.worker import Worker

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((ROOT / "sample" / "golden.json").read_text())
NOW = 1_000_000.0


def settings(**kw):
    return Settings(demo_docs_dir=str(ROOT / "sample" / "docs"), **kw)


@pytest.fixture
def svc(store):
    return EvalOpsService(store, settings(), judge_model=HeuristicJudgeModel(), clock=lambda: NOW)


def trace(i, ts, question="how many retries", answer="Quillstream retries failed batches and the default max_retries is 5. [1]", latency=100.0, status="ok", release="v1",
          ctx=("Quillstream retries failed batches. The default max_retries is 5.",)):
    spans = [{"id": f"sp{i:06d}a", "kind": "retrieval", "name": "retrieve", "start_ts": ts, "end_ts": ts + 0.01,
              "output": [{"doc_id": "retries.md", "text": c} for c in ctx]},
             {"id": f"sp{i:06d}b", "kind": "llm", "name": "generate", "start_ts": ts + 0.01, "end_ts": ts + latency / 1000,
              "model": "gemini-3.8-flash", "tokens_in": 100, "tokens_out": 20}]
    return {"id": f"tr{i:07d}", "name": "chat", "start_ts": ts, "end_ts": ts + latency / 1000, "input": question,
            "output": answer, "status": status, "release": release, "spans": spans, "user_id": f"u{i % 5}"}


def test_ingest_redacts_aggregates_and_is_idempotent(svc, project):
    t = trace(1, NOW - 100, question="my email is ann@x.io", answer="ok")
    assert svc.ingest(project, {"traces": [t]}) == {"accepted": 1, "rejected": []}
    svc.ingest(project, {"traces": [t]})                                       # SDK retry of the same batch
    got = svc.store.get_trace(project, "tr0000001")
    assert got["input_json"] == "my email is [EMAIL]"
    assert got["tokens_in"] == 100 and got["tokens_out"] == 20 and got["cost_usd"] == 0.0
    assert len(svc.store.list_traces(project)) == 1 and len(got["spans"]) == 2


def test_ingest_rejects_bad_traces_individually(svc, project):
    good = trace(1, NOW - 10)
    backwards = {**trace(2, NOW - 10), "end_ts": NOW - 20}
    future = trace(3, NOW + 10 * 86400)
    res = svc.ingest(project, {"traces": [good, backwards, future]})
    assert res["accepted"] == 1 and {r["index"] for r in res["rejected"]} == {1, 2}


def test_ingest_cannot_overwrite_another_tenant(svc, store):
    a, b = store.create_project("a"), store.create_project("b")
    svc.ingest(a, {"traces": [trace(1, NOW - 10, answer="A's data")]})
    res = svc.ingest(b, {"traces": [trace(1, NOW - 10, answer="hijack")]})
    assert res["accepted"] == 0 and res["rejected"][0]["reason"] == "id_conflict"
    assert store.get_trace(a, "tr0000001")["output_json"] == "A's data"


def test_ssrf_guard():
    check_target_allowed("demo:v1", "")
    check_target_allowed("https://app.example.com/v1/chat", "app.example.com")
    for bad, allow in (("https://evil.example.com/x", "app.example.com"), ("http://169.254.169.254/latest", "169.254.169.254"),
                       ("http://localhost:8000/x", ""), ("ftp://x/y", "x"), ("nonsense", "")):
        with pytest.raises(TargetNotAllowed):
            check_target_allowed(bad, allow)


def dataset(svc, project):
    return svc.create_dataset(project, DatasetIn(name="golden", items=golden_to_items(GOLDEN)))


def run_and_wait(svc, project, target, **kw):
    sub = svc.submit_eval_run(project, {"dataset": "golden", "target": target, **kw})
    assert Worker(svc).run_once() is True
    return sub["run_id"]


def test_eval_run_end_to_end_through_the_queue(svc, project):
    assert dataset(svc, project)["created"] is True
    rid = run_and_wait(svc, project, "demo:v1", name="baseline")
    run = svc.store.get_run(project, rid)
    assert run["status"] == "done" and run["summary"]["n_items"] == 42 and run["summary"]["recall_at_k"] == 1.0
    assert len(svc.store.get_results(rid)) == 42


def test_gate_via_service_passes_harmless_and_fails_regression(svc, project):
    dataset(svc, project)
    base = run_and_wait(svc, project, "demo:v1")
    good = run_and_wait(svc, project, "demo:v4-more-context")
    bad = run_and_wait(svc, project, "demo:v2-over-refusal")
    assert svc.compare_runs(project, good, base)["passed"] is True
    report = svc.compare_runs(project, bad, base)
    assert report["passed"] is False and report["diagnosis"]["wrong_refusal"] > 5 and report["worst_items"]
    md = gate_markdown(report)
    assert "FAILED" in md and "refusal_accuracy" in md and "wrong_refusal" in md


def test_gate_refuses_runs_on_different_dataset_versions(svc, project):
    dataset(svc, project)
    base = run_and_wait(svc, project, "demo:v1")
    svc.create_dataset(project, DatasetIn(name="golden", items=golden_to_items(GOLDEN[:-1])))     # edited -> v2
    new = run_and_wait(svc, project, "demo:v1")
    report = svc.compare_runs(project, new, base)
    assert not report["passed"] and "dataset changed" in report["failures"][0]


def test_failed_run_records_the_reason_and_the_worker_survives(svc, project):
    dataset(svc, project)
    sub = svc.submit_eval_run(project, {"dataset": "golden", "target": "demo:v1"})
    svc.store._exec("UPDATE eval_runs SET target = 'demo:nope' WHERE id = ?", (sub["run_id"],))
    assert Worker(svc).run_once() is True
    run = svc.store.get_run(project, sub["run_id"])
    assert run["status"] == "failed" and "unknown demo variant" in run["error"]
    assert svc.store.get_job(project, sub["job_id"])["status"] == "failed"
    with pytest.raises(ValueError):
        svc.compare_runs(project, sub["run_id"], sub["run_id"])               # cannot compare a failed run


def test_submit_validates_dataset_and_target(svc, project):
    with pytest.raises(LookupError):
        svc.submit_eval_run(project, {"dataset": "missing", "target": "demo:v1"})
    dataset(svc, project)
    with pytest.raises(TargetNotAllowed):
        svc.submit_eval_run(project, {"dataset": "golden", "target": "http://localhost:9/x"})


def test_judge_run_and_calibration_flow(svc, project):
    dataset(svc, project)
    rid = run_and_wait(svc, project, "demo:v1", judge=True)
    results = svc.store.get_results(rid)
    assert any(r["metrics"].get("judge_faithfulness") is not None for r in results)
    for r in results:                                   # "human" labels: here derived from the lexical metric on purpose
        if r["metrics"].get("faithfulness") is not None:
            svc.add_human_label(project, rid, r["item_key"], "faithfulness", 1 if r["metrics"]["faithfulness"] >= 0.7 else 0)
    report = svc.calibration(project, rid)
    assert report["pairs_used"] >= 30 and report["agreement"] is not None
    with pytest.raises(ValueError):
        svc.add_human_label(project, rid, "q01", "faithfulness", 0.5)


def test_tenant_cannot_see_another_projects_runs(svc, store, project):
    dataset(svc, project)
    rid = run_and_wait(svc, project, "demo:v1")
    other = store.create_project("other")
    assert store.get_run(other, rid) is None
    with pytest.raises(LookupError):
        svc.compare_runs(other, rid, rid)


# ------------------------------------------------------------------ online evaluation and monitoring
def test_evaluate_trace_scores_grounded_and_ungrounded_answers(svc, project):
    svc.ingest(project, {"traces": [trace(1, NOW - 50), trace(2, NOW - 40, answer="Quillstream runs on a blockchain ledger of doom.")]})
    scores = {}
    for tid in ("tr0000001", "tr0000002"):
        t = svc.store.get_trace(project, tid)
        scores[tid] = evaluate_trace(t, t["spans"])
    assert scores["tr0000001"]["faithfulness"] == 1.0 and scores["tr0000002"]["faithfulness"] == 0.0
    assert contexts_from_spans(svc.store.get_trace(project, "tr0000001")["spans"])


def test_online_eval_scores_each_trace_once_and_respects_the_judge_budget(store, project):
    s = settings(online_sample_rate=1.0, online_judge_budget_per_hour=2)
    svc = EvalOpsService(store, s, judge_model=HeuristicJudgeModel(), clock=lambda: NOW)
    svc.ingest(project, {"traces": [trace(i, NOW - 100 + i) for i in range(6)]})
    first = svc.online_eval(project)
    assert first["scored"] == 6 and first["judged"] == 2 and first["judge_budget_left"] == 0
    assert svc.online_eval(project)["scored"] == 0                              # nothing is scored twice


def test_sampling_is_deterministic_and_close_to_the_rate():
    ids = [f"trace-{i:05d}" for i in range(4000)]
    picked = [sampled(i, 0.1) for i in ids]
    assert picked == [sampled(i, 0.1) for i in ids] and 0.07 < sum(picked) / len(ids) < 0.13
    assert not sampled("x", 0) and sampled("x", 1)


def steady(n, ts0, span, **kw):
    return [trace(i + kw.pop("offset", 0), ts0 + span * i / n, **kw) for i in range(n)]


def test_alert_rules_fire_only_with_enough_data_and_stay_quiet_when_healthy():
    healthy = window_stats([{"latency_ms": 100.0, "status": "ok", "tokens_in": 1, "tokens_out": 1, "cost_usd": 0.0}] * 50)
    assert evaluate_alerts(healthy, healthy) == []
    tiny = window_stats([{"latency_ms": 100.0, "status": "error", "tokens_in": 0, "tokens_out": 0, "cost_usd": None}] * 3)
    assert evaluate_alerts(tiny, healthy) == []                                 # 3 errors is not an incident
    erroring = window_stats([{"latency_ms": 100.0, "status": "error", "tokens_in": 0, "tokens_out": 0, "cost_usd": None}] * 30)
    assert [a.rule for a in evaluate_alerts(erroring, healthy)] == ["error_rate"]
    silent = window_stats([])
    assert [a.rule for a in evaluate_alerts(silent, healthy)] == ["no_traffic"]
    assert evaluate_alerts(silent, silent) == []                                # nothing before, nothing now: not an outage


def test_monitor_end_to_end_detects_latency_and_quality_regression_with_cooldown(store, project):
    s = settings()
    svc = EvalOpsService(store, s, judge_model=HeuristicJudgeModel(), clock=lambda: NOW)
    hour = 3600
    ref = [trace(i, NOW - hour - 80000 + i * 100, latency=100.0 + (i % 7)) for i in range(300)]
    bad = [trace(1000 + i, NOW - hour + i * 60, latency=900.0 + (i % 7),
                 answer="Quillstream stores everything on a blockchain ledger of doom.") for i in range(40)]
    svc.ingest(project, {"traces": ref[:100]})
    svc.ingest(project, {"traces": ref[100:200]})
    svc.ingest(project, {"traces": ref[200:]})
    svc.ingest(project, {"traces": bad})
    svc.online_eval(project)
    first = svc.monitor(project)
    rules = {a.rule for a in first["fired"]}
    assert "latency_p95_ratio" in rules and "score_drop:faithfulness" in rules
    assert svc.monitor(project)["fired"] == []                                  # cooldown: not repeated every minute
    assert len(svc.monitor(project)["suppressed"]) >= 2
    assert {a["rule"] for a in store.recent_alerts(project)} >= {"latency_p95_ratio", "score_drop:faithfulness"}


def test_maintenance_runs_on_schedule(store, project):
    t = [NOW]
    svc = EvalOpsService(store, settings(maintenance_interval_s=60), clock=lambda: t[0])
    svc.ingest(project, {"traces": [trace(1, NOW - 10)]})
    w = Worker(svc, clock=lambda: t[0])
    first = w.maintenance()
    assert first[project]["scored"] == 1 and "purged" in first[project]
    assert w.maintenance() == {}                                                # too soon
    t[0] += 61
    assert project in w.maintenance()


def test_purge_applies_retention(store, project):
    svc = EvalOpsService(store, settings(retention_days=1), clock=lambda: NOW)
    svc.ingest(project, {"traces": [trace(1, NOW - 3 * 86400), trace(2, NOW - 100)]})
    assert svc.purge(project) == 1 and svc.store.get_trace(project, "tr0000002")
    assert svc.overview(project)["n"] == 1
