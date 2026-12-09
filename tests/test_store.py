import threading

import pytest
from conftest import make_span, make_trace

from evalops.store import IdConflict, SqliteStore
from evalops.store.postgres import qmark_to_format
from evalops.store.schema import TABLE_NAMES, TABLES, postgres_migration


def test_schema_is_idempotent(store):
    store.init_schema()
    store.init_schema()
    assert store.ping()


def test_postgres_migration_covers_every_table_and_enables_rls():
    sql = postgres_migration()
    for t in TABLE_NAMES:
        assert f"CREATE TABLE IF NOT EXISTS {t} " in sql
        assert f"ALTER TABLE {t} ENABLE ROW LEVEL SECURITY;" in sql
    assert "REVOKE ALL ON ALL TABLES" in sql
    assert len(TABLES) >= len(TABLE_NAMES)


def test_qmark_translation():
    assert qmark_to_format("SELECT * FROM t WHERE a = ? AND b = ?") == "SELECT * FROM t WHERE a = %s AND b = %s"
    assert qmark_to_format("name LIKE 'a%'") == "name LIKE 'a%%'"      # literal percent is doubled for psycopg


def test_no_sql_uses_string_formatting_of_values():
    # every dynamic fragment in base.py is a column/table name from a constant list; values are always '?'
    import inspect

    from evalops.store import base
    src = inspect.getsource(base)
    assert "% (" not in src and ".format(" not in src


def test_project_and_keys(store):
    pid = store.create_project("a")
    assert store.create_project("a") == pid                         # idempotent
    kid = store.add_api_key(pid, "hash1", "ek_abcd", "admin", "ci")
    assert store.find_api_key("hash1")["project_id"] == pid
    assert store.revoke_api_key(pid, kid) is True
    assert store.find_api_key("hash1") is None                       # revoked keys stop working
    assert store.revoke_api_key("other-project", kid) is False


def test_trace_roundtrip_and_idempotent_upsert(store, project):
    store.upsert_trace(make_trace(project), [make_span(project, "t0000001")])
    store.upsert_trace(make_trace(project, latency_ms=300.0), [make_span(project, "t0000001")])   # retry of same batch
    got = store.get_trace(project, "t0000001")
    assert got["latency_ms"] == 300.0 and len(got["spans"]) == 1
    assert len(store.list_traces(project)) == 1


def test_tenant_isolation_on_read(store):
    a, b = store.create_project("a"), store.create_project("b")
    store.upsert_trace(make_trace(a), [])
    assert store.get_trace(b, "t0000001") is None
    assert store.list_traces(b) == []


def test_cannot_overwrite_another_projects_trace(store):
    a, b = store.create_project("a"), store.create_project("b")
    store.upsert_trace(make_trace(a, output_json='"A secret"'), [])
    with pytest.raises(IdConflict):
        store.upsert_trace(make_trace(b, output_json='"hijacked"'), [])
    assert store.get_trace(a, "t0000001")["output_json"] == "A secret"


def test_span_conflict_rolls_back_the_whole_trace(store):
    a, b = store.create_project("a"), store.create_project("b")
    store.upsert_trace(make_trace(a, "t0000001"), [make_span(a, "t0000001", "s0000001")])
    with pytest.raises(IdConflict):
        store.upsert_trace(make_trace(b, "t0000002"), [make_span(b, "t0000002", "s0000001")])   # span id taken by A
    assert store.get_trace(b, "t0000002") is None                    # nothing from the failed batch was kept


def test_list_filters_and_window(store, project):
    store.upsert_trace(make_trace(project, "t0000001", start_ts=100.0), [])
    store.upsert_trace(make_trace(project, "t0000002", start_ts=200.0, status="error", error="x"), [])
    store.upsert_trace(make_trace(project, "t0000003", start_ts=300.0, env="ci"), [])
    assert [t["id"] for t in store.list_traces(project)] == ["t0000003", "t0000002", "t0000001"]
    assert [t["id"] for t in store.list_traces(project, status="error")] == ["t0000002"]
    assert [t["id"] for t in store.list_traces(project, since=150.0, until=250.0)] == ["t0000002"]
    assert len(store.trace_window(project, 0, 1000, env="prod")) == 2


def test_scores_and_unscored(store, project):
    store.upsert_trace(make_trace(project, "t0000001", start_ts=100.0), [])
    store.upsert_trace(make_trace(project, "t0000002", start_ts=110.0), [])
    store.add_score(project, "trace", "t0000001", "faithfulness", 0.9, "metric")
    left = store.unscored_traces(project, "faithfulness", since=0, limit=10)
    assert [t["id"] for t in left] == ["t0000002"]
    assert store.score_window(project, "faithfulness", 0, 1000)[0]["value"] == 0.9


def test_human_vs_judge_pairs(store, project):
    store.add_score(project, "result", "r1", "faithfulness", 1.0, "human")
    store.add_score(project, "result", "r1", "faithfulness", 0.8, "judge")
    store.add_score(project, "result", "r2", "faithfulness", 0.0, "human")           # no judge score: not paired
    pairs = store.human_vs_judge(project, "faithfulness", "faithfulness")
    assert pairs == [{"target_id": "r1", "human": 1.0, "judge": 0.8}]


def test_purge_removes_old_traces_spans_and_scores(store, project):
    store.upsert_trace(make_trace(project, "t0000001", start_ts=10.0), [make_span(project, "t0000001")])
    store.upsert_trace(make_trace(project, "t0000002", start_ts=500.0), [])
    store.add_score(project, "trace", "t0000001", "x", 1.0, "metric")
    assert store.purge_traces(project, before=100.0) == 1
    assert store.get_trace(project, "t0000001") is None
    assert store.trace_spans(project, "t0000001") == []
    assert store.get_trace(project, "t0000002") is not None


ITEMS = [{"id": "q1", "question": "a?", "keywords": ["x"]}, {"id": "q2", "question": "b?", "answerable": False}]


def test_datasets_are_versioned_and_immutable(store, project):
    first = store.create_dataset(project, "golden", "", ITEMS)
    again = store.create_dataset(project, "golden", "", ITEMS)
    assert again["id"] == first["id"] and again["created"] is False        # same content: no new version
    changed = store.create_dataset(project, "golden", "", ITEMS + [{"id": "q3", "question": "c?"}])
    assert changed["version"] == 2 and changed["fingerprint"] != first["fingerprint"]
    assert len(store.get_dataset_items(first["id"])) == 2                   # old version untouched
    assert store.get_dataset(project, name="golden")["version"] == 2
    items = store.get_dataset_items(first["id"])
    assert items[1]["answerable"] is False and items[0]["keywords"] == ["x"]


def test_runs_and_results(store, project):
    ds = store.create_dataset(project, "g", "", ITEMS)
    rid = store.create_run(project, ds["id"], "demo:v1", name="r1")
    store.add_results(rid, [{"item_key": "q1", "answer": "ok", "metrics": {"m": 1.0}, "latency_ms": 5.0}])
    store.add_results(rid, [{"item_key": "q1", "answer": "ok2", "metrics": {"m": 0.5}}])     # re-run overwrites, no dup
    store.finish_run(rid, "done", {"m": 0.5})
    run = store.get_run(project, rid)
    assert run["status"] == "done" and run["summary"] == {"m": 0.5} and run["dataset_name"] == "g"
    res = store.get_results(rid)
    assert len(res) == 1 and res[0]["answer"] == "ok2"
    assert store.get_run("other", rid) is None


def test_job_claim_is_exclusive(store, project):
    jid = store.enqueue_job(project, "eval_run", {"run_id": "x"})
    claimed = []

    def worker(name):
        job = store.claim_job(name)
        if job:
            claimed.append((name, job["id"]))

    threads = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(claimed) == 1 and claimed[0][1] == jid                      # exactly one worker got it
    assert store.claim_job("late") is None


def test_stale_jobs_are_recovered_then_failed(store, project):
    jid = store.enqueue_job(project, "eval_run", {})
    store.claim_job("w")
    assert store.recover_stale_jobs(older_than=1e12) == 1                  # died once -> queued again
    assert store.get_job(project, jid)["status"] == "queued"
    store.claim_job("w")
    store.claim_job("w")                                                    # no-op (already running)
    store._exec("UPDATE jobs SET attempts = 3, status = 'running' WHERE id = ?", (jid,))
    assert store.recover_stale_jobs(older_than=1e12) == 1
    assert store.get_job(project, jid)["status"] == "failed"


def test_prompt_versions_and_labels(store, project):
    assert store.save_prompt(project, "answer", "v1 text", "") == 1
    assert store.save_prompt(project, "answer", "v2 text", "production") == 2
    assert store.get_prompt(project, "answer")["template"] == "v2 text"
    assert store.get_prompt(project, "answer", version=1)["template"] == "v1 text"
    assert store.get_prompt(project, "answer", label="production")["version"] == 2
    assert store.get_prompt(project, "nope") is None


def test_alert_history(store, project):
    assert store.last_alert_ts(project, "r") is None
    store.add_alert(project, "r", "warning", 0.5, 0.1, "msg")
    assert store.last_alert_ts(project, "r") is not None
    assert store.recent_alerts(project)[0]["message"] == "msg"


def test_file_database_survives_reopen(tmp_path):
    path = str(tmp_path / "x.db")
    s = SqliteStore(path)
    s.init_schema()
    pid = s.create_project("p")
    s.close()
    s2 = SqliteStore(path)
    assert s2.get_project_by_name("p")["id"] == pid
    s2.close()
