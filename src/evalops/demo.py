"""`evalops demo`: an offline tour of the whole platform. No API key, no network, a throw-away database.
Every number it prints is computed by the real code on the sample corpus. It is a demonstration of mechanics
on a TOY corpus (10 documents, 42 questions), not a benchmark of any real system.
"""
import json
import tempfile
import time
from pathlib import Path

from .config import Settings
from .metrics.judge import HeuristicJudgeModel
from .model import DatasetIn
from .redact import redact_text
from .report import gate_markdown, summary_table
from .service import EvalOpsService, golden_to_items
from .store import SqliteStore
from .tracing import MemorySink, Tracer
from .worker import Worker


def _find_sample() -> Path:
    for base in (Path.cwd(), Path(__file__).resolve().parents[2]):
        if (base / "sample" / "golden.json").exists():
            return base / "sample"
    raise SystemExit("run `evalops demo` from the project folder (it needs ./sample)")


def _h(n, title):
    print(f"\n{'=' * 78}\n{n}. {title}\n{'=' * 78}")


def _synthetic_trace(i, ts, answer, latency, question="how many retries does quillstream do"):
    ctx = "Quillstream retries failed batches. The number of attempts is controlled by max_retries, default 5."
    return {"id": f"demo{i:08d}", "name": "chat", "user_id": f"user{i % 9}", "release": "v1", "start_ts": ts,
            "end_ts": ts + latency / 1000.0, "input": question, "output": answer,
            "spans": [{"id": f"dsp{i:08d}a", "kind": "retrieval", "name": "retrieve", "start_ts": ts, "end_ts": ts + 0.01,
                       "output": [{"doc_id": "retries.md", "text": ctx}]},
                      {"id": f"dsp{i:08d}b", "kind": "llm", "name": "generate", "start_ts": ts + 0.01,
                       "end_ts": ts + latency / 1000.0, "model": "gemini-3.8-flash", "tokens_in": 300, "tokens_out": 40}]}


def run_demo():
    sample = _find_sample()
    golden = json.loads((sample / "golden.json").read_text(encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="evalops-demo-")
    settings = Settings(demo_docs_dir=str(sample / "docs"), sqlite_path=f"{tmp}/demo.db", online_sample_rate=1.0,
                        online_judge_budget_per_hour=0)
    store = SqliteStore(settings.sqlite_path)
    store.init_schema()
    svc = EvalOpsService(store, settings, judge_model=HeuristicJudgeModel())
    pid = store.create_project("demo")

    _h(1, "A versioned golden dataset")
    ds = svc.create_dataset(pid, DatasetIn(name="golden", items=golden_to_items(golden)))
    again = svc.create_dataset(pid, DatasetIn(name="golden", items=golden_to_items(golden)))
    print(f"version {ds['version']}, fingerprint {ds['fingerprint']}, {len(golden)} questions "
          f"({sum(1 for g in golden if not g.get('answerable', True))} unanswerable on purpose)")
    print(f"uploading the same content again: created={again['created']} (same version, nothing duplicated)")

    def run_and_wait(target, **kw):
        sub = svc.submit_eval_run(pid, {"dataset": "golden", "target": target, "name": target, **kw})
        Worker(svc).run_once()
        return sub["run_id"]

    _h(2, "Baseline evaluation (queued, then run by the worker)")
    base = run_and_wait("demo:v1")
    summary = store.get_run(pid, base)["summary"]
    print(summary_table({k: v for k, v in summary.items() if k != "diagnosis"}))
    print("\nwhere answers fall short:", summary["diagnosis"])
    print("(incomplete_answer = the extractive demo 'model' quotes 1-2 sentences, so it misses some keywords)")

    _h(3, "The regression gate on three candidate changes")
    runs = {v: run_and_wait(f"demo:{v}") for v in ("v4-more-context", "v2-over-refusal", "v3-bad-query")}
    for variant, rid in runs.items():
        report = svc.compare_runs(pid, rid, base)
        print(f"\n--- {variant}: {'PASSED' if report['passed'] else 'FAILED'}")
        for r in report["rows"]:
            if r["status"] not in ("ok", "n/a"):
                ci = f" interval [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if r.get("ci") else ""
                print(f"    {r['metric']:<22}{r['status']:<12} {r['note']}{ci}")
        for f in report["failures"]:
            print("    FAIL:", f)
        print("    diagnosis:", report["diagnosis"])
    print("\nFull markdown report for the over-refusal change (this is what CI posts on the pull request):\n")
    print(gate_markdown(svc.compare_runs(pid, runs["v2-over-refusal"], base)))

    _h(4, "Same dataset, edited: the gate refuses to compare")
    svc.create_dataset(pid, DatasetIn(name="golden", items=golden_to_items(golden[:-1])))
    edited = run_and_wait("demo:v1")
    print(svc.compare_runs(pid, edited, base)["failures"][0])

    _h(5, "Is the LLM judge any good? (SYNTHETIC labels: the mechanics only)")
    svc.create_dataset(pid, DatasetIn(name="golden", items=golden_to_items(golden)))     # back to the original content
    judged = run_and_wait("demo:v1", judge=True)
    n = 0
    for r in store.get_results(judged):
        kw = r["metrics"].get("answer_keyword_rate")
        good = (kw is not None and kw >= 0.5) if kw is not None else r["metrics"]["refusal_accuracy"] == 1.0
        svc.add_human_label(pid, judged, r["item_key"], "helpfulness", 1 if good else 0)
        n += 1
    cal = svc.calibration(pid, judged, judge_metric="judge_helpfulness", label_name="helpfulness")
    print(f"{n} labels, produced by a RULE (keyword coverage), NOT by a human. Your real labels must come from reading answers.")
    print(f"judge agreement {cal['agreement']:.2f}, kappa {cal['kappa']:.2f}")
    print("confusion:", cal["confusion"])
    print("verdict:", cal["verdict"])

    _h(6, "Tracing SDK: what your app emits")
    sink = MemorySink()
    tracer = Tracer(sink, env="prod", release="v1")
    with tracer.trace("chat", user_id="u1", input="how many retries?") as t:
        with tracer.span("retrieve", kind="retrieval", input="how many retries?") as s:
            s.set(output=[{"doc_id": "retries.md", "text": "max_retries defaults to 5"}])
        with tracer.span("generate", kind="llm", model="gemini-3.8-flash") as s:
            s.set(output="The default is 5. [1]", tokens_in=120, tokens_out=9)
        t.set(output="The default is 5. [1]")
    emitted = sink.traces[0]
    print(f"trace '{emitted['name']}' with {len(emitted['spans'])} spans: "
          f"{[(sp['name'], sp['kind'], sp['parent_id'] is None) for sp in emitted['spans']]}")

    _h(7, "Privacy: personal data is removed BEFORE storage")
    risky = _synthetic_trace(1, time.time() - 30, "ok", 100.0,
                             question="I am ann@example.com, card 4242 4242 4242 4242, call 415-555-0134")
    svc.ingest(pid, {"traces": [risky]})
    print("sent  :", risky["input"])
    print("stored:", store.get_trace(pid, "demo00000001")["input_json"])
    print("same rule on its own:", redact_text("key AIza" + "x" * 35))

    _h(8, "Production monitoring: a healthy day, then a bad hour")
    now = time.time()
    good = "Quillstream retries failed batches and the default max_retries is 5. [1]"
    bad = "Quillstream stores every batch on a private blockchain ledger for auditors."
    healthy = [_synthetic_trace(100 + i, now - 7200 - 70000 + i * 230, good, 110.0 + (i % 9)) for i in range(300)]
    broken = [_synthetic_trace(1000 + i, now - 3500 + i * 80, bad, 950.0 + (i % 9)) for i in range(40)]
    for chunk in (healthy[:100], healthy[100:200], healthy[200:], broken):
        svc.ingest(pid, {"traces": chunk})
    total = 0
    while True:                                    # scoring works in batches of 200; the worker loops the same way
        done = svc.online_eval(pid)["scored"]
        total += done
        if done == 0:
            break
    print(f"online evaluation scored {total} traces (lexical metrics on all; judge budget is 0 in this demo)")
    result = svc.monitor(pid)
    for a in result["fired"]:
        print(f"  [{a.severity:<8}] {a.rule}: {a.message}")
    print("running the monitor again straight away:", len(svc.monitor(pid)["fired"]), "new alerts "
          f"({len(svc.monitor(pid)['suppressed'])} repeats suppressed by the cooldown)")

    _h(9, "What the dashboard's overview page shows")
    ov = svc.overview(pid, hours=24)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ov.items() if k != "scores"})
    print("score means:", {k: round(v, 3) for k, v in ov["scores"].items() if v is not None})
    store.close()
