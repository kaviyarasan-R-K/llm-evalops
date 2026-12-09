"""The `evalops` command. Works against whatever database the environment points at (SQLite file by default,
Supabase when EVALOPS_DATABASE_URL is set), so the same commands manage your laptop and your production.
"""
import csv
import json
import sys
import threading
from pathlib import Path

import click

from . import __version__
from .auth import bootstrap, generate_key
from .config import ConfigError, Settings
from .gate import DEFAULT_OPS, DEFAULT_RULES, MetricRule, compare, summarize
from .model import DatasetIn
from .report import gate_markdown, summary_table
from .runner import diagnosis_counts
from .service import EvalOpsService, golden_to_items
from .store import SqliteStore, open_store


def _boot(db: str | None = None):
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        raise click.ClickException(str(exc))
    store = SqliteStore(db) if db else open_store(settings)
    store.init_schema()
    return settings, store, EvalOpsService(store, settings)


def _project(store, name: str) -> str:
    return store.create_project(name)


@click.group()
@click.version_option(__version__)
def main():
    """EvalOps: LLM evaluation and observability."""


# ------------------------------------------------------------------ setup
@main.command("init-db")
def init_db():
    """Create the tables (safe to run again) and the bootstrap admin key if configured."""
    settings, store, _ = _boot()
    pid = bootstrap(store, settings.bootstrap_admin_key)
    click.echo(f"database ready ({store.dialect})" + (f"; bootstrap project {pid}" if pid else ""))


@main.group()
def key():
    """API keys."""


@key.command("create")
@click.option("--project", default="default")
@click.option("--role", type=click.Choice(["ingest", "admin"]), default="ingest")
@click.option("--label", default="")
def key_create(project, role, label):
    """Create a key. It is printed ONCE; only its hash is stored."""
    _, store, _ = _boot()
    plain, prefix, digest = generate_key()
    store.add_api_key(_project(store, project), digest, prefix, role, label)
    click.echo(plain)


# ------------------------------------------------------------------ datasets and evaluation
@main.command("dataset-load")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--name", default="golden")
@click.option("--project", default="default")
def dataset_load(path, name, project):
    """Load a golden set (JSON list of {id, question, answerable, expected_docs, keywords})."""
    _, store, svc = _boot()
    items = golden_to_items(json.loads(Path(path).read_text(encoding="utf-8")))
    res = svc.create_dataset(_project(store, project), DatasetIn(name=name, items=items))
    click.echo(f"dataset '{name}' version {res['version']} fingerprint {res['fingerprint']} "
               f"({'new' if res['created'] else 'unchanged'})")


@main.command("eval")
@click.option("--dataset", default="golden")
@click.option("--target", required=True, help="demo:v1 or an http(s) URL")
@click.option("--name", default="")
@click.option("--release", default="")
@click.option("--judge/--no-judge", default=False)
@click.option("--project", default="default")
def eval_cmd(dataset, target, name, release, judge, project):
    """Run an evaluation NOW, in this process (no worker needed). Prints the run id and the metrics."""
    settings, store, svc = _boot()
    pid = _project(store, project)
    sub = svc.submit_eval_run(pid, {"dataset": dataset, "target": target, "name": name, "release": release,
                                    "judge": judge})
    store.finish_job(sub["job_id"], "done", {"note": "run inline by the CLI"})
    summary = svc.execute_eval_run(pid, sub["run_id"])
    click.echo(f"run {sub['run_id']}\n")
    click.echo(summary_table({k: v for k, v in summary.items() if k != "diagnosis"}))
    click.echo(f"\ndiagnosis: {summary['diagnosis']}")


@main.command("gate")
@click.option("--candidate", required=True, help="run id")
@click.option("--baseline", required=True, help="run id")
@click.option("--project", default="default")
@click.option("--markdown", type=click.Path(), help="also write the report to this file")
def gate_cmd(candidate, baseline, project, markdown):
    """Compare two runs. Exit code 1 if the candidate regressed."""
    _, store, svc = _boot()
    report = svc.compare_runs(_project(store, project), candidate, baseline)
    text = gate_markdown(report)
    click.echo(text)
    if markdown:
        Path(markdown).write_text(text, encoding="utf-8")
    sys.exit(0 if report["passed"] else 1)


@main.command("ci")
@click.option("--golden", required=True, type=click.Path(exists=True))
@click.option("--target", required=True)
@click.option("--baseline", "baseline_path", required=True, type=click.Path(),
              help="baseline file committed to the repo (eval/baseline.json)")
@click.option("--write-baseline", is_flag=True, help="write/overwrite the baseline instead of comparing")
@click.option("--rules", type=click.Path(exists=True), help="JSON list of metric rules to override the defaults")
@click.option("--markdown", type=click.Path(), help="write the PR-comment text here")
def ci_cmd(golden, target, baseline_path, write_baseline, rules, markdown):
    """The command CI runs. Uses a throw-away in-memory database and a baseline FILE, so it needs no server.
    Exit code 0 = pass, 1 = regression. This is the heart of 'testing for AI'."""
    settings = Settings.from_env()
    store = SqliteStore(":memory:")
    store.init_schema()
    svc = EvalOpsService(store, settings)
    pid = store.create_project("ci")
    ds = svc.create_dataset(pid, DatasetIn(name="golden", items=golden_to_items(json.loads(Path(golden).read_text()))))
    sub = svc.submit_eval_run(pid, {"dataset": "golden", "target": target, "name": "ci"})
    svc.execute_eval_run(pid, sub["run_id"])
    results = store.get_results(sub["run_id"])
    summary = summarize(results)
    if write_baseline:
        Path(baseline_path).write_text(json.dumps({
            "dataset_fingerprint": ds["fingerprint"], "target": target, "summary": summary,
            "results": [{k: r[k] for k in ("item_key", "metrics", "latency_ms", "cost_usd", "error", "diagnosis")}
                        for r in results]}, indent=1, sort_keys=True), encoding="utf-8")
        click.echo(f"baseline written to {baseline_path} ({len(results)} items, dataset {ds['fingerprint']})")
        click.echo(summary_table(summary))
        return
    if not Path(baseline_path).exists():
        raise click.ClickException(f"no baseline at {baseline_path}; create one deliberately with --write-baseline")
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    metric_rules = [MetricRule(**d) for d in json.loads(Path(rules).read_text())] if rules else DEFAULT_RULES
    report = compare(results, base["results"], metric_rules, DEFAULT_OPS, ds["fingerprint"], base["dataset_fingerprint"])
    report["candidate_run"] = {"target": target, "dataset_name": "golden", "dataset_version": ds["version"]}
    report["baseline_run"] = {"target": base["target"]}
    report["diagnosis"] = diagnosis_counts(results)
    text = gate_markdown(report)
    click.echo(text)
    if markdown:
        Path(markdown).write_text(text, encoding="utf-8")
    sys.exit(0 if report["passed"] else 1)


# ------------------------------------------------------------------ human labels and judge calibration
@main.command("labels-export")
@click.option("--run", "run_id", required=True)
@click.option("--out", required=True, type=click.Path())
@click.option("--project", default="default")
def labels_export(run_id, out, project):
    """Write a CSV of answers for a human to label (fill the 'label' column with 1 = good or 0 = bad)."""
    _, store, _ = _boot()
    pid = _project(store, project)
    run = store.get_run(pid, run_id)
    if run is None:
        raise click.ClickException("run not found")
    questions = {i["id"]: i["question"] for i in store.get_dataset_items(run["dataset_id"])}
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item_key", "question", "answer", "evidence", "label"])
        for r in store.get_results(run_id):
            w.writerow([r["item_key"], questions.get(r["item_key"], ""), r["answer"],
                        " | ".join(c["text"][:200] for c in r["contexts"][:2]), ""])
    click.echo(f"wrote {out}. Label each row 1 (answer is faithful to the evidence) or 0, then run labels-import.")


@main.command("labels-import")
@click.option("--run", "run_id", required=True)
@click.option("--file", "path", required=True, type=click.Path(exists=True))
@click.option("--name", default="faithfulness")
@click.option("--project", default="default")
def labels_import(run_id, path, name, project):
    _, store, svc = _boot()
    pid = _project(store, project)
    n = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if (row.get("label") or "").strip() in ("0", "1"):
                svc.add_human_label(pid, run_id, row["item_key"], name, float(row["label"]))
                n += 1
    click.echo(f"imported {n} labels")


@main.command("calibrate")
@click.option("--run", "run_id", required=True)
@click.option("--judge-metric", default="judge_faithfulness")
@click.option("--label-name", default="faithfulness")
@click.option("--project", default="default")
def calibrate_cmd(run_id, judge_metric, label_name, project):
    """How well does the judge agree with your human labels?"""
    _, store, svc = _boot()
    click.echo(json.dumps(svc.calibration(_project(store, project), run_id, judge_metric, label_name), indent=2))


# ------------------------------------------------------------------ operations
@main.command("monitor")
@click.option("--project", default="default")
def monitor_cmd(project):
    """Score new traces, check alert rules now, print what fired."""
    _, store, svc = _boot()
    pid = _project(store, project)
    click.echo(f"online eval: {svc.online_eval(pid)}")
    result = svc.monitor(pid)
    for a in result["fired"]:
        click.echo(f"[{a.severity}] {a.rule}: {a.message}")
    click.echo(f"{len(result['fired'])} alert(s) fired, {len(result['suppressed'])} suppressed by cooldown")


@main.command("purge")
@click.option("--project", default="default")
def purge_cmd(project):
    """Delete traces older than EVALOPS_RETENTION_DAYS."""
    _, store, svc = _boot()
    click.echo(f"deleted {svc.purge(_project(store, project))} traces")


@main.command("worker")
def worker_cmd():
    """Run the job worker in this process (a Render Background Worker runs exactly this)."""
    from .worker import Worker

    _, _, svc = _boot()
    stop = threading.Event()
    try:
        Worker(svc, "cli").run_forever(stop)
    except KeyboardInterrupt:
        stop.set()


@main.command("serve")
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000, type=int)
def serve(host, port):
    """Start the API. (Needs the 'serve' extra.)"""
    import uvicorn

    uvicorn.run("evalops.api:app_factory", host=host, port=port, factory=True)


@main.command("migration")
def migration():
    """Print the Postgres/Supabase migration SQL."""
    from .store.schema import postgres_migration

    click.echo(postgres_migration())


@main.command("demo")
def demo_cmd():
    """An offline tour of everything (no API key needed). Prints real results."""
    from .demo import run_demo

    run_demo()


if __name__ == "__main__":
    main()
