import threading
import time

import pytest

from evalops.tracing import HttpSink, MemorySink, Tracer


def make():
    sink = MemorySink()
    ticks = iter(x * 0.1 for x in range(1000))
    return Tracer(sink, env="ci", release="v9", clock=lambda: next(ticks)), sink


def test_trace_with_nested_spans_records_parents_tokens_and_cost():
    tracer, sink = make()
    with tracer.trace("chat", user_id="u1", input="q?") as t:
        with tracer.span("retrieve", kind="retrieval") as r:
            r.set(output=[{"doc_id": "a.md", "text": "x"}])
            with tracer.span("inner") as inner:
                inner.set(output=1)
        with tracer.span("generate", kind="llm", model="example-paid-model") as g:
            g.set(output="a", tokens_in=1_000_000, tokens_out=500_000)
        t.set(output="a")
    trace = sink.traces[0]
    by = {s["name"]: s for s in trace["spans"]}
    assert trace["env"] == "ci" and trace["release"] == "v9" and trace["status"] == "ok"
    assert by["inner"]["parent_id"] == by["retrieve"]["id"]
    assert by["retrieve"]["parent_id"] is None and by["generate"]["parent_id"] is None
    assert by["generate"]["cost_usd"] == pytest.approx(1.0 + 2.0)        # $1/M in + $4/M out (illustrative table)
    assert trace["end_ts"] > trace["start_ts"]


def test_exceptions_are_recorded_and_reraised_untouched():
    tracer, sink = make()
    with pytest.raises(ZeroDivisionError):
        with tracer.trace("chat"):
            with tracer.span("risky"):
                1 / 0
    trace = sink.traces[0]
    assert trace["status"] == "error" and "ZeroDivisionError" in trace["error"]
    assert trace["spans"][0]["status"] == "error"


def test_span_outside_a_trace_is_a_harmless_noop():
    tracer, sink = make()
    with tracer.span("orphan") as s:
        s.set(output="x")
    assert sink.traces == []


def test_observe_decorator_inside_and_outside_a_trace():
    tracer, sink = make()

    @tracer.observe(kind="tool")
    def add(a, b):
        return a + b

    assert add(1, 2) == 3                                             # no active trace -> its own one-span trace
    with tracer.trace("outer"):
        add(3, 4)                                                     # active trace -> becomes a span
    assert len(sink.traces) == 2
    assert sink.traces[0]["spans"][0]["output"] == 3
    assert sink.traces[1]["name"] == "outer" and sink.traces[1]["spans"][0]["name"] == "add"


def test_a_broken_sink_never_breaks_the_application():
    class Boom:
        def emit(self, t):
            raise RuntimeError("sink down")
    tracer = Tracer(Boom())
    with tracer.trace("chat"):
        pass
    assert tracer.errors == 1


def test_disabled_tracer_records_nothing():
    sink = MemorySink()
    tracer = Tracer(sink, enabled=False)
    with tracer.trace("x"):
        with tracer.span("y"):
            pass
    assert sink.traces == []


def test_concurrent_traces_do_not_mix_spans():
    tracer, sink = Tracer(MemorySink()), None
    sink = tracer.sink

    def work(n):
        with tracer.trace(f"t{n}"):
            for i in range(5):
                with tracer.span(f"s{n}-{i}"):
                    time.sleep(0.001)
    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(sink.traces) == 6
    for tr in sink.traces:
        n = tr["name"][1:]
        assert all(s["name"].startswith(f"s{n}-") for s in tr["spans"]) and len(tr["spans"]) == 5


class FakeResp:
    def __init__(self, code):
        self.status_code, self.text = code, ""


def test_http_sink_batches_and_flushes():
    calls = []
    sink = HttpSink("http://x", "ek_k", batch_size=3, flush_interval=0.05,
                    post=lambda url, json, headers, timeout: calls.append((url, len(json["traces"]), headers)) or FakeResp(202))
    for i in range(7):
        sink.emit({"id": f"t{i}"})
    assert sink.flush(3.0)
    sink.close()
    assert sum(n for _, n, _ in calls) == 7 and sink.sent == 7 and max(n for _, n, _ in calls) <= 3
    assert calls[0][0] == "http://x/v1/ingest" and calls[0][2]["Authorization"] == "Bearer ek_k"


def test_http_sink_retries_server_errors_but_not_client_errors():
    attempts = []
    codes = iter([503, 503, 202])
    sink = HttpSink("http://x", "k", flush_interval=0.02, sleep=lambda s: None,
                    post=lambda url, **kw: attempts.append(1) or FakeResp(next(codes)))
    sink.emit({"id": "a"})
    sink.flush(3.0)
    assert len(attempts) == 3 and sink.sent == 1
    attempts.clear()
    bad = HttpSink("http://x", "k", flush_interval=0.02, sleep=lambda s: None,
                   post=lambda url, **kw: attempts.append(1) or FakeResp(422))
    bad.emit({"id": "b"})
    bad.flush(3.0)
    assert len(attempts) == 1 and bad.failed == 1                      # a rejected payload is not retried forever


def test_http_sink_drops_instead_of_blocking_when_the_queue_is_full():
    gate = threading.Event()
    sink = HttpSink("http://x", "k", queue_size=3, batch_size=1, flush_interval=0.01,
                    post=lambda url, **kw: gate.wait(2) or FakeResp(202))
    started = time.time()
    for i in range(50):
        sink.emit({"id": str(i)})
    assert time.time() - started < 1.0 and sink.dropped > 0            # the app was never blocked
    gate.set()
    sink.close()
