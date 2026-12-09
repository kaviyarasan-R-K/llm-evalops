"""A "target" is the application under test: a function that takes a question and returns an answer plus
the passages it used. The evaluator does not care how the app works inside, only about this contract:

    ask(question) -> TargetOutput(answer, contexts=[{"doc_id": ..., "text": ...}, ...], ...)

Three kinds: DemoRag (offline, built in), HttpTarget (any app that exposes the contract over HTTP, such as
Project 5), and FunctionTarget (any Python callable).
"""
import time
from dataclasses import dataclass, field
from typing import Callable

from .pricing import cost_usd


@dataclass
class TargetOutput:
    answer: str = ""
    contexts: list = field(default_factory=list)       # [{"doc_id": str, "text": str, "score": float?}]
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None
    model: str = ""
    error: str | None = None


class FunctionTarget:
    def __init__(self, fn: Callable[[str], "TargetOutput | str"], name: str = "function"):
        self.fn, self.name = fn, name

    def ask(self, question: str) -> TargetOutput:
        start = time.perf_counter()
        result = self.fn(question)
        if isinstance(result, str):
            result = TargetOutput(answer=result)
        if not result.latency_ms:
            result.latency_ms = (time.perf_counter() - start) * 1000.0
        return result


class HttpTarget:
    """Calls POST <url> with {"question": "..."} and expects JSON like
        {"answer": "...", "contexts": [{"doc_id": "x.md", "text": "..."}], "model": "...",
         "tokens_in": 12, "tokens_out": 30}
    The URL must be an application YOU own (the evaluator will send it your whole dataset)."""

    def __init__(self, url: str, headers: dict | None = None, timeout: float = 60.0):
        self.url, self.headers, self.timeout = url, headers or {}, timeout
        self.name = url

    def ask(self, question: str) -> TargetOutput:
        import requests

        start = time.perf_counter()
        try:
            resp = requests.post(self.url, json={"question": question}, headers=self.headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:                          # noqa: BLE001
            return TargetOutput(latency_ms=(time.perf_counter() - start) * 1000.0, error=f"{type(exc).__name__}: {exc}")
        latency = float(data.get("latency_ms") or (time.perf_counter() - start) * 1000.0)
        tin, tout = int(data.get("tokens_in") or 0), int(data.get("tokens_out") or 0)
        model = str(data.get("model") or "")
        contexts = [{"doc_id": str(c.get("doc_id", "")), "text": str(c.get("text", ""))}
                    for c in (data.get("contexts") or []) if isinstance(c, dict)]
        return TargetOutput(answer=str(data.get("answer", "")), contexts=contexts, latency_ms=latency,
                            tokens_in=tin, tokens_out=tout, cost_usd=data.get("cost_usd", cost_usd(model, tin, tout)),
                            model=model)


def build_target(spec: str, docs_dir: str | None = None, headers: dict | None = None):
    """'demo:v1' -> built-in offline app (variant v1);  'http(s)://...' -> HttpTarget."""
    if spec.startswith(("http://", "https://")):
        return HttpTarget(spec, headers=headers)
    if spec.startswith("demo:"):
        from .demo_rag import DemoRag

        return DemoRag.variant(spec.split(":", 1)[1], docs_dir)
    raise ValueError(f"unknown target '{spec}'. Use demo:<variant> or an http(s):// URL")
