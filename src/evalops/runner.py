"""Run a dataset through a target, score every answer, and attribute every failure to a stage.

For each item:   ask the app  ->  compute metrics  ->  diagnose  ->  one result row.
One item failing (a timeout, a crash) never stops the run; it becomes a row with a diagnosis of 'target_error'.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable

from .metrics import (answer_relevance_lexical, citation_stats, context_keyword_recall, context_precision,
                      faithfulness_lexical, hit_rate, is_refusal, keyword_hit_rate, mrr, ndcg_at_k,
                      recall_at_k, refusal_correct)
from .targets import TargetOutput


def default_metrics(k: int = 4, judges: dict | None = None) -> Callable:
    """Returns metrics(item, output) -> {metric_name: float | None}.
    `judges` maps a metric name to a Judge, e.g. {"judge_faithfulness": Judge(model, "faithfulness")}."""
    judges = judges or {}

    def compute(item: dict, out: TargetOutput) -> dict:
        doc_ids = [c.get("doc_id", "") for c in out.contexts]
        texts = [c.get("text", "") for c in out.contexts]
        expected = item.get("expected_docs") or []
        has_cite, valid_cite = citation_stats(out.answer, len(out.contexts))
        m = {
            "recall_at_k": recall_at_k(doc_ids, expected, k),
            "hit_rate": hit_rate(doc_ids, expected, k),
            "mrr": mrr(doc_ids, expected),
            "ndcg_at_k": ndcg_at_k(doc_ids, expected, k),
            "context_precision": context_precision(doc_ids, expected),
            "context_keyword_recall": context_keyword_recall(texts, item.get("keywords") or []),
            "faithfulness": faithfulness_lexical(out.answer, texts),
            "answer_relevance": answer_relevance_lexical(item["question"], out.answer),
            "answer_keyword_rate": keyword_hit_rate(out.answer, item.get("keywords") or []),
            "citation_rate": has_cite,
            "citation_validity": valid_cite,
            "refusal_accuracy": refusal_correct(out.answer, item.get("answerable", True)),
        }
        if out.error:                       # a crash is a failure, not a missing value
            m["refusal_accuracy"] = 0.0
            m["faithfulness"] = None
        for name, judge in judges.items():
            if out.error or not out.answer:
                m[name] = None
                continue
            res = judge.judge(item["question"], out.answer, texts, item.get("expected_output"))
            m[name] = res.score if res.valid else None
        return m

    return compute


def diagnose(item: dict, out: TargetOutput, metrics: dict) -> str:
    """Which stage most likely failed? Order matters: a retrieval miss is the ROOT cause of a wrong refusal."""
    if out.error:
        return "target_error"
    refused = is_refusal(out.answer)
    if not item.get("answerable", True):
        return "ok" if refused else "should_have_refused"
    recall = metrics.get("recall_at_k")
    if recall is not None and recall < 1.0:
        return "retrieval_miss"
    if refused:
        return "wrong_refusal"
    faith = metrics.get("faithfulness")
    if faith is not None and faith < 0.7:
        return "unfaithful"
    kw = metrics.get("answer_keyword_rate")
    if kw is not None and kw < 1.0:
        return "incomplete_answer"
    return "ok"


def run_items(items, target, metrics_fn: Callable, concurrency: int = 4, timeout: float = 60.0, progress=None):
    """Returns result rows (dicts) in the same order as `items`."""
    def one(item):
        started = time.perf_counter()
        try:
            out = target.ask(item["question"])
        except Exception as exc:            # noqa: BLE001 a crashing app must not stop the evaluation
            out = TargetOutput(latency_ms=(time.perf_counter() - started) * 1000.0,
                               error=f"{type(exc).__name__}: {exc}")
        metrics = metrics_fn(item, out)
        return {
            "item_key": item["id"], "answer": out.answer, "contexts": [
                {"doc_id": c.get("doc_id", ""), "text": c.get("text", "")[:1500]} for c in out.contexts],
            "latency_ms": out.latency_ms, "tokens_in": out.tokens_in, "tokens_out": out.tokens_out,
            "cost_usd": out.cost_usd, "error": out.error, "metrics": metrics,
            "diagnosis": diagnose(item, out, metrics),
        }

    results = []
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(one, it) for it in items]
        for n, (item, fut) in enumerate(zip(items, futures), start=1):
            try:
                results.append(fut.result(timeout=timeout))
            except FutureTimeout:
                results.append({"item_key": item["id"], "answer": "", "contexts": [], "latency_ms": timeout * 1000.0,
                                "tokens_in": 0, "tokens_out": 0, "cost_usd": None, "error": "evaluation timeout",
                                "metrics": {"refusal_accuracy": 0.0}, "diagnosis": "target_error"})
            if progress:
                progress(n, len(items))
    return results


def diagnosis_counts(results) -> dict:
    counts: dict = {}
    for r in results:
        counts[r["diagnosis"]] = counts.get(r["diagnosis"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))
