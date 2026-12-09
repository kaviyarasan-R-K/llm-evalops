import json

import pytest

from evalops.metrics import (answer_relevance_lexical, citation_stats, context_keyword_recall, context_precision,
                             exact_match, faithfulness_lexical, hit_rate, is_refusal, json_valid, keyword_hit_rate,
                             mrr, ndcg_at_k, precision_at_k, recall_at_k, refusal_correct, token_f1)


def test_recall_precision_hit_mrr():
    got, rel = ["a", "b", "c", "d"], ["b", "z"]
    assert recall_at_k(got, rel, 2) == 0.5
    assert recall_at_k(got, rel, 1) == 0.0
    assert precision_at_k(got, rel, 2) == 0.5
    assert hit_rate(got, rel, 2) == 1.0 and hit_rate(got, rel, 1) == 0.0
    assert mrr(got, rel) == 0.5
    assert mrr(["x"], rel) == 0.0


def test_duplicate_chunks_from_one_doc_do_not_inflate_rank():
    assert mrr(["a", "a", "a", "b"], ["b"]) == 0.5         # b is the 2nd DOCUMENT, not the 4th chunk
    assert recall_at_k(["a", "a", "a", "b"], ["b"], 2) == 1.0


def test_unanswerable_items_are_not_applicable_not_zero():
    for fn in (lambda: recall_at_k(["a"], [], 3), lambda: mrr(["a"], []), lambda: ndcg_at_k(["a"], [], 3),
               lambda: hit_rate(["a"], [], 3), lambda: precision_at_k(["a"], [], 3), lambda: context_precision(["a"], [])):
        assert fn() is None


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k(["r", "x"], ["r"], 2) == 1.0
    assert ndcg_at_k(["x", "r"], ["r"], 2) < 1.0
    assert ndcg_at_k(["x", "y"], ["r"], 2) == 0.0


def test_context_precision_prefers_relevant_first():
    assert context_precision(["r", "x"], ["r"]) == 1.0
    assert context_precision(["x", "r"], ["r"]) == 0.5


def test_refusal_detection_and_correctness():
    assert is_refusal("I could not find this in the documentation.")
    assert not is_refusal("The default is 5 retries.")
    assert refusal_correct("I could not find this in the documentation.", answerable=False) == 1.0
    assert refusal_correct("The default is 5.", answerable=False) == 0.0
    assert refusal_correct("I could not find this.", answerable=True) == 0.0


def test_keyword_hit_rate():
    assert keyword_hit_rate("Python 3.10 is required", ["3", "10"]) == 1.0
    assert keyword_hit_rate("Python 3 only", ["3", "10"]) == 0.5
    assert keyword_hit_rate("anything", []) is None


def test_faithfulness_detects_invented_claims():
    ctx = ["Quillstream retries failed batches. The number of attempts is controlled by max_retries which defaults to 5."]
    grounded = "Quillstream retries failed batches and the attempts are controlled by max_retries. [1]"
    invented = "Quillstream stores every batch in an encrypted blockchain ledger for auditors."
    assert faithfulness_lexical(grounded, ctx) == 1.0
    assert faithfulness_lexical(invented, ctx) == 0.0
    assert faithfulness_lexical("I could not find this in the documentation.", ctx) is None


def test_answer_relevance_and_context_recall():
    assert answer_relevance_lexical("what is the retry limit", "The retry limit is 5.") == 1.0
    assert answer_relevance_lexical("what is the retry limit", "Bananas are yellow.") == 0.0
    assert context_keyword_recall(["max retries defaults to 5"], ["5"]) == 1.0
    assert context_keyword_recall(["nothing"], ["5"]) == 0.0


def test_citation_stats():
    assert citation_stats("It is 5. [1]", 3) == (1.0, 1.0)
    assert citation_stats("It is 5. [7]", 3) == (1.0, 0.0)           # cites a passage that does not exist
    assert citation_stats("It is 5.", 3) == (0.0, None)              # no citation at all
    assert citation_stats("I could not find this.", 3) == (None, None)


def test_text_metrics():
    assert exact_match("The Answer.", "the answer") == 1.0
    assert token_f1("a b c", "a b d") == pytest.approx(2 / 3)
    assert token_f1("", "") == 1.0
    assert json_valid(json.dumps({"a": 1}), ["a"]) == 1.0
    assert json_valid('{"a": 1}', ["b"]) == 0.0
    assert json_valid("not json") == 0.0
