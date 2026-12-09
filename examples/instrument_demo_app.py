"""Instrument an app with the EvalOps SDK. Run it two ways:

    python examples/instrument_demo_app.py                     # offline: traces are kept in memory and summarised
    EVALOPS_URL=https://your-api.onrender.com EVALOPS_INGEST_KEY=ek_... python examples/instrument_demo_app.py
                                                                # real: traces are sent to your deployed EvalOps

The app being traced is the built-in demo RAG (BM25 + an extractive 'model'), standing in for YOUR app.
Replace `answer_question` with a call into your real pipeline; the tracing code around it stays the same.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evalops.demo_rag import DemoRag                      # noqa: E402
from evalops.tracing import HttpSink, MemorySink, Tracer  # noqa: E402

rag = DemoRag(ROOT / "sample" / "docs")
url, key = os.environ.get("EVALOPS_URL"), os.environ.get("EVALOPS_INGEST_KEY")
sink = HttpSink(url, key) if url and key else MemorySink()
tracer = Tracer(sink, env="prod", release=os.environ.get("RELEASE", "v1"))


def answer_question(question: str, user_id: str) -> str:
    with tracer.trace("chat", user_id=user_id, input=question) as t:
        with tracer.span("retrieve", kind="retrieval", input=question) as s:
            out = rag.ask(question)
            s.set(output=[{"doc_id": c["doc_id"], "text": c["text"]} for c in out.contexts])
        with tracer.span("generate", kind="llm", model=out.model) as s:
            s.set(output=out.answer, tokens_in=out.tokens_in, tokens_out=out.tokens_out)
        t.set(output=out.answer)
        return out.answer


questions = [g["question"] for g in json.loads((ROOT / "sample" / "golden.json").read_text())]
for i, q in enumerate(questions):
    answer_question(q, user_id=f"user{i % 7}")
tracer.flush(30)

if isinstance(sink, MemorySink):
    print(f"{len(sink.traces)} traces captured in memory; first one:")
    first = sink.traces[0]
    print(json.dumps({k: first[k] for k in ("name", "env", "release", "input", "output", "status")}, indent=1))
    print("spans:", [(s["name"], s["kind"], s["parent_id"]) for s in first["spans"]])
else:
    print(f"sent={sink.sent} dropped={sink.dropped} failed={sink.failed}")
    sink.close()
