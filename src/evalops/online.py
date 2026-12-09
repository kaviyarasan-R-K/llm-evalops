"""Online evaluation: score real production traces after the fact.

You cannot judge every request (cost) and you cannot judge none (blindness). The recipe:
  * cheap deterministic metrics on EVERY unscored trace
  * the LLM judge only on a deterministic SAMPLE, and never more than a per-hour budget
Sampling by a hash of the trace id means the same traces are chosen on every run (reproducible, no bias
toward the first or last rows).
"""
import hashlib

from .metrics import answer_relevance_lexical, citation_stats, faithfulness_lexical, is_refusal
from .util import now as _now

LEXICAL = ("faithfulness", "answer_relevance", "citation_validity", "refused")


def sampled(trace_id: str, rate: float) -> bool:
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    return int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < rate


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("question", "query", "text", "answer", "output", "content"):
            if isinstance(value.get(key), str):
                return value[key]
    return str(value)


def contexts_from_spans(spans) -> list[str]:
    """Passages retrieved during the trace: the output of 'retrieval' spans (list of strings or {'text': ...})."""
    out = []
    for s in spans:
        if s.get("kind") != "retrieval":
            continue
        payload = s.get("output_json")
        for item in (payload if isinstance(payload, list) else []):
            out.append(item["text"] if isinstance(item, dict) and "text" in item else str(item))
    return out


def evaluate_trace(trace: dict, spans: list[dict]) -> dict:
    """Lexical scores for one trace -> {name: float}. Missing evidence -> the metric is simply absent."""
    question, answer = _text(trace.get("input_json")), _text(trace.get("output_json"))
    contexts = contexts_from_spans(spans)
    scores = {"refused": 1.0 if is_refusal(answer) else 0.0}
    if contexts:
        f = faithfulness_lexical(answer, contexts)
        if f is not None:
            scores["faithfulness"] = f
        _, valid = citation_stats(answer, len(contexts))
        if valid is not None:
            scores["citation_validity"] = valid
    r = answer_relevance_lexical(question, answer)
    if r is not None:
        scores["answer_relevance"] = r
    return scores


def run_online_eval(store, project_id: str, settings, judge=None, now: float | None = None,
                    lookback_s: float = 86400.0, batch: int = 200) -> dict:
    """Score recent unscored production traces. Returns counts."""
    now = _now() if now is None else now
    todo = store.unscored_traces(project_id, "refused", since=now - lookback_s, limit=batch)
    scored = judged = 0
    budget_left = settings.online_judge_budget_per_hour - store.count_scores_since(project_id, "judge", now - 3600.0)
    for t in todo:
        spans = store.trace_spans(project_id, t["id"])
        for name, value in evaluate_trace(t, spans).items():
            store.add_score(project_id, "trace", t["id"], name, value, "metric")
        scored += 1
        if judge is not None and budget_left > 0 and sampled(t["id"], settings.online_sample_rate):
            contexts = contexts_from_spans(spans)
            res = judge.judge(_text(t.get("input_json")), _text(t.get("output_json")), contexts)
            if res.valid:
                store.add_score(project_id, "trace", t["id"], f"judge_{judge.rubric}", res.score, "judge",
                                comment=(res.reasoning or "")[:500])
                judged += 1
                budget_left -= 1
    return {"scored": scored, "judged": judged, "judge_budget_left": max(0, budget_left)}
