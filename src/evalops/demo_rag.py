"""A tiny offline RAG app to evaluate (BM25 search + an extractive "model"). It exists so the whole platform
can be demonstrated and tested with no API key. Its variants are DELIBERATE regressions, so you can watch the
regression gate catch them:

    v1                   the baseline
    v2-over-refusal      refuses too often (support threshold far too high)
    v3-bad-query         a "query rewriter" bug that keeps only the first two words of the question
    v4-more-context      retrieves more passages (a change that should NOT fail the gate)
"""
import re
import time
from pathlib import Path

from .bm25 import BM25
from .pricing import cost_usd
from .targets import TargetOutput
from .textutil import tokenize

REFUSAL = "I could not find this in the documentation."
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")

VARIANTS = {
    "v1": dict(top_k=4, min_support=0.25, query_words=None, sentences=2),
    "v2-over-refusal": dict(top_k=4, min_support=0.70, query_words=None, sentences=2),
    "v3-bad-query": dict(top_k=4, min_support=0.25, query_words=2, sentences=2),
    "v4-more-context": dict(top_k=6, min_support=0.25, query_words=None, sentences=2),
}


def load_sections(docs_dir) -> list[dict]:
    """Every '## heading' section of every markdown file is one passage."""
    passages = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        heading, buf = path.stem, []

        def flush():
            body = " ".join(" ".join(buf).split())
            if body:
                passages.append({"doc_id": path.name, "heading": heading, "text": f"{heading}. {body}"})
            buf.clear()

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                flush()
                heading = line.lstrip("#").strip()
            else:
                buf.append(line)
        flush()
    return passages


class DemoRag:
    def __init__(self, docs_dir, top_k=4, min_support=0.25, query_words=None, sentences=2, name="demo"):
        self.name, self.top_k, self.min_support = name, top_k, min_support
        self.query_words, self.sentences = query_words, sentences
        self.passages = load_sections(docs_dir)
        self._tokens = [tokenize(p["text"]) for p in self.passages]
        self._sets = [set(t) for t in self._tokens]
        self._bm25 = BM25(self._tokens)

    @classmethod
    def variant(cls, name: str, docs_dir):
        if name not in VARIANTS:
            raise ValueError(f"unknown demo variant '{name}'. Known: {', '.join(VARIANTS)}")
        if docs_dir is None:
            raise ValueError("demo targets need docs_dir (the folder of markdown documents)")
        return cls(docs_dir, name=f"demo:{name}", **VARIANTS[name])

    def _support(self, q_words, i) -> float:
        total = sum(self._bm25.idf_of(w) for w in q_words)
        if total <= 0:
            return 0.0
        return sum(self._bm25.idf_of(w) for w in q_words if w in self._sets[i]) / total

    def ask(self, question: str) -> TargetOutput:
        start = time.perf_counter()
        q_tokens = tokenize(question)
        if self.query_words:
            q_tokens = q_tokens[: self.query_words]
        scores = self._bm25.scores(q_tokens)
        order = [i for i in sorted(range(len(scores)), key=lambda i: -scores[i]) if scores[i] > 0][: self.top_k]
        contexts = [{"doc_id": self.passages[i]["doc_id"], "text": self.passages[i]["text"], "score": scores[i]}
                    for i in order]
        words = set(q_tokens)
        if not order or self._support(words, order[0]) < self.min_support:
            answer = REFUSAL
        else:
            picks = []
            for n, i in enumerate(order[:2], start=1):
                best, best_score = "", 0.0
                for sentence in _SENT.split(self.passages[i]["text"]):
                    toks = tokenize(sentence)
                    if len(toks) < 3:
                        continue
                    score = len(words & set(toks)) / (1.0 + 0.05 * len(toks))
                    if score > best_score:
                        best, best_score = sentence.strip(), score
                if best:
                    picks.append((best_score, n, best))
            top = picks[0][0] if picks else 0
            answer = " ".join(f"{s} [{n}]" for sc, n, s in picks[: self.sentences] if sc >= 0.8 * top) or REFUSAL
        tin = max(1, int((len(question.split()) + sum(len(c["text"].split()) for c in contexts)) * 1.3))
        tout = max(1, int(len(answer.split()) * 1.3))
        return TargetOutput(answer=answer, contexts=contexts, latency_ms=(time.perf_counter() - start) * 1000.0,
                            tokens_in=tin, tokens_out=tout, cost_usd=cost_usd("extractive-v1", tin, tout),
                            model="extractive-v1")
