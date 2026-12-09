import pytest

from evalops.store import SqliteStore


@pytest.fixture
def store():
    s = SqliteStore(":memory:")
    s.init_schema()
    yield s
    s.close()


@pytest.fixture
def project(store):
    return store.create_project("acme")


def make_trace(project_id, trace_id="t0000001", **kw):
    base = {
        "id": trace_id, "project_id": project_id, "name": "chat", "user_id": "u1", "session_id": None,
        "env": "prod", "release_tag": "v1", "input_json": '"hi"', "output_json": '"hello"', "status": "ok",
        "error": None, "start_ts": 1000.0, "latency_ms": 120.0, "tokens_in": 10, "tokens_out": 5,
        "cost_usd": 0.0, "tags": "[]", "metadata": "{}", "created_at": 1000.0,
    }
    base.update(kw)
    return base


def make_span(project_id, trace_id, span_id="s0000001", **kw):
    base = {
        "id": span_id, "trace_id": trace_id, "project_id": project_id, "parent_id": None, "kind": "llm",
        "name": "generate", "input_json": None, "output_json": None, "start_ts": 1000.0, "latency_ms": 100.0,
        "model": "gemini-3.8-flash", "tokens_in": 10, "tokens_out": 5, "cost_usd": 0.0, "status": "ok",
        "error": None, "metadata": "{}",
    }
    base.update(kw)
    return base
