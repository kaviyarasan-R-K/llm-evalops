import json
from pathlib import Path

import pytest

from evalops.gate import compare, summarize
from evalops.metrics.judge import HeuristicJudgeModel, Judge
from evalops.runner import default_metrics, diagnose, diagnosis_counts, run_items
from evalops.targets import FunctionTarget, TargetOutput, build_target

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "sample" / "docs"
GOLDEN = json.loads((ROOT / "sample" / "golden.json").read_text())


@pytest.fixture(scope="module")
def items():
    return [{**g} for g in GOLDEN]


def run(variant, items, **kw):
    return run_items(items, build_target(f"demo:{variant}", str(DOCS)), default_metrics(4), **kw)


def test_baseline_demo_app_is_good_on_the_golden_set(items):
    s = summarize(run("v1", items))
    assert s["recall_at_k"] == 1.0 and s["mrr"] >= 0.95
    assert s["refusal_accuracy"] >= 0.95 and s["faithfulness"] >= 0.95
    assert s["error_rate"] == 0.0 and s["n_items"] == 42


def test_each_deliberate_regression_is_caught_by_the_gate(items):
    base = run("v1", items)
    # v3 is caught through MRR; its recall drop (3 items of 37) is within noise on a set this small, and the gate says so
    for variant, expected_metric in (("v2-over-refusal", "refusal_accuracy"), ("v3-bad-query", "mrr")):
        report = compare(run(variant, items), base)
        assert not report["passed"], variant
        assert any(expected_metric in f for f in report["failures"]), (variant, report["failures"])


def test_a_harmless_change_does_not_fail_the_gate(items):
    report = compare(run("v4-more-context", items), run("v1", items))
    assert report["passed"], report["failures"]


def test_diagnosis_attributes_failures_to_the_right_stage(items):
    over = diagnosis_counts(run("v2-over-refusal", items))
    assert over.get("wrong_refusal", 0) > 5
    bad_q = diagnosis_counts(run("v3-bad-query", items))
    assert bad_q.get("retrieval_miss", 0) >= 3 and bad_q["retrieval_miss"] > bad_q.get("wrong_refusal", 0)


def test_diagnose_unit_cases():
    ans = lambda t: TargetOutput(answer=t)                                           # noqa: E731
    item = {"question": "q", "answerable": True, "expected_docs": ["a.md"], "keywords": ["5"]}
    assert diagnose(item, TargetOutput(error="boom"), {}) == "target_error"
    assert diagnose(item, ans("It is 5."), {"recall_at_k": 0.0}) == "retrieval_miss"
    assert diagnose(item, ans("I could not find this."), {"recall_at_k": 1.0}) == "wrong_refusal"
    assert diagnose(item, ans("Stuff."), {"recall_at_k": 1.0, "faithfulness": 0.2}) == "unfaithful"
    assert diagnose(item, ans("Stuff."), {"recall_at_k": 1.0, "faithfulness": 1.0, "answer_keyword_rate": 0.0}) == "incomplete_answer"
    assert diagnose(item, ans("It is 5."), {"recall_at_k": 1.0, "faithfulness": 1.0, "answer_keyword_rate": 1.0}) == "ok"
    unans = {"question": "q", "answerable": False, "expected_docs": [], "keywords": []}
    assert diagnose(unans, ans("The price is $9."), {}) == "should_have_refused"
    assert diagnose(unans, ans("I could not find this."), {}) == "ok"


def test_a_crashing_target_becomes_a_scored_failure_not_a_crashed_run(items):
    def flaky(q):
        if "Python" in q:
            raise RuntimeError("upstream exploded")
        return TargetOutput(answer="I could not find this in the documentation.")
    rows = run_items(items[:6], FunctionTarget(flaky), default_metrics(4))
    assert len(rows) == 6
    bad = [r for r in rows if r["error"]]
    assert bad and all(r["diagnosis"] == "target_error" and r["metrics"]["refusal_accuracy"] == 0.0 for r in bad)


def test_judges_add_metrics_and_invalid_judgements_are_none(items):
    judges = {"judge_faithfulness": Judge(HeuristicJudgeModel(), "faithfulness")}
    rows = run_items(items[:5], build_target("demo:v1", str(DOCS)), default_metrics(4, judges))
    assert all("judge_faithfulness" in r["metrics"] for r in rows)
    broken = {"judge_faithfulness": Judge(lambda p: "garbage", "faithfulness", max_retries=0)}
    rows = run_items(items[:3], build_target("demo:v1", str(DOCS)), default_metrics(4, broken))
    assert all(r["metrics"]["judge_faithfulness"] is None for r in rows)


def test_runner_preserves_item_order_with_concurrency(items):
    rows = run("v1", items, concurrency=8)
    assert [r["item_key"] for r in rows] == [i["id"] for i in items]


def test_unknown_target_specs_are_rejected():
    with pytest.raises(ValueError):
        build_target("nonsense")
    with pytest.raises(ValueError):
        build_target("demo:v99", str(DOCS))
