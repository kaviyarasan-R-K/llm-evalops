import csv
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from evalops.auth import authenticate
from evalops.cli import main
from evalops.store import SqliteStore

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("EVALOPS_SQLITE_PATH", str(tmp_path / "cli.db"))
    monkeypatch.setenv("EVALOPS_DEMO_DOCS_DIR", str(ROOT / "sample" / "docs"))
    monkeypatch.delenv("EVALOPS_DATABASE_URL", raising=False)
    return tmp_path


def run(*args, expect=0):
    result = CliRunner().invoke(main, list(args))
    assert result.exit_code == expect, result.output
    return result.output


def last_word(text, prefix="run "):
    return next(line for line in text.splitlines() if line.startswith(prefix)).split()[1]


def test_key_create_prints_a_key_that_authenticates(env):
    run("init-db")
    key = run("key", "create", "--role", "admin", "--label", "ci").strip()
    store = SqliteStore(str(env / "cli.db"))
    assert key.startswith("ek_") and authenticate(store, f"Bearer {key}").role == "admin"


def test_eval_gate_flow_and_exit_codes(env):
    out = run("dataset-load", str(ROOT / "sample" / "golden.json"))
    assert "version 1" in out and "new" in out
    assert "unchanged" in run("dataset-load", str(ROOT / "sample" / "golden.json"))
    base = last_word(run("eval", "--target", "demo:v1", "--name", "base"))
    same = last_word(run("eval", "--target", "demo:v1"))
    bad = last_word(run("eval", "--target", "demo:v2-over-refusal"))
    assert "PASSED" in run("gate", "--candidate", same, "--baseline", base)
    out = run("gate", "--candidate", bad, "--baseline", base, "--markdown", str(env / "r.md"), expect=1)
    assert "FAILED" in out and "refusal_accuracy" in (env / "r.md").read_text()


def test_ci_command_writes_baseline_then_passes_then_fails(env):
    golden, baseline = str(ROOT / "sample" / "golden.json"), str(env / "baseline.json")
    out = run("ci", "--golden", golden, "--target", "demo:v1", "--baseline", baseline, "--write-baseline")
    assert "baseline written" in out and json.loads(Path(baseline).read_text())["dataset_fingerprint"]
    assert "PASSED" in run("ci", "--golden", golden, "--target", "demo:v1", "--baseline", baseline)
    assert "PASSED" in run("ci", "--golden", golden, "--target", "demo:v4-more-context", "--baseline", baseline)
    out = run("ci", "--golden", golden, "--target", "demo:v3-bad-query", "--baseline", baseline,
              "--markdown", str(env / "pr.md"), expect=1)
    assert "FAILED" in out and (env / "pr.md").exists()
    run("ci", "--golden", golden, "--target", "demo:v1", "--baseline", str(env / "missing.json"), expect=1)


def test_ci_refuses_when_the_golden_set_was_edited_after_the_baseline(env):
    golden, baseline = ROOT / "sample" / "golden.json", str(env / "baseline.json")
    run("ci", "--golden", str(golden), "--target", "demo:v1", "--baseline", baseline, "--write-baseline")
    edited = env / "edited.json"
    edited.write_text(json.dumps(json.loads(golden.read_text())[:-1]))
    out = run("ci", "--golden", str(edited), "--target", "demo:v1", "--baseline", baseline, expect=1)
    assert "dataset changed" in out


def test_repository_baseline_matches_the_repository_golden_set(env):
    """If someone edits sample/golden.json without regenerating eval/baseline.json, CI would fail: catch it here."""
    out = run("ci", "--golden", str(ROOT / "sample" / "golden.json"), "--target", "demo:v1",
              "--baseline", str(ROOT / "eval" / "baseline.json"))
    assert "PASSED" in out


def test_label_export_import_and_calibrate(env):
    run("dataset-load", str(ROOT / "sample" / "golden.json"))
    rid = last_word(run("eval", "--target", "demo:v1", "--judge"))
    path = env / "labels.csv"
    run("labels-export", "--run", rid, "--out", str(path))
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert len(rows) == 42 and set(rows[0]) == {"item_key", "question", "answer", "evidence", "label"}
    for r in rows:
        r["label"] = "1" if "[" in r["answer"] else "0"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert "imported 42 labels" in run("labels-import", "--run", rid, "--file", str(path))
    report = json.loads(run("calibrate", "--run", rid))
    assert report["pairs_used"] >= 30 and "verdict" in report


def test_monitor_purge_and_migration_commands(env):
    run("init-db")
    assert "0 alert(s) fired" in run("monitor")
    assert "deleted 0 traces" in run("purge")
    assert "ENABLE ROW LEVEL SECURITY" in run("migration")


def test_bad_configuration_is_a_clear_error_not_a_stack_trace(env, monkeypatch):
    monkeypatch.setenv("EVALOPS_ONLINE_SAMPLE_RATE", "10")
    out = run("init-db", expect=1)
    assert "ONLINE_SAMPLE_RATE" in out and "Traceback" not in out


def test_the_offline_demo_runs_and_shows_every_section(env, monkeypatch):
    monkeypatch.chdir(ROOT)
    out = run("demo")
    for marker in ("1. A versioned golden dataset", "FAILED", "dataset changed", "DO NOT TRUST", "[EMAIL]",
                   "score_drop:faithfulness", "repeats suppressed by the cooldown"):
        assert marker in out, marker
