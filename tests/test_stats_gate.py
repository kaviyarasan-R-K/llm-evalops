import numpy as np
import pytest

from evalops.drift import describe_psi, psi, total_variation
from evalops.gate import DEFAULT_RULES, MetricRule, OpsRule, compare, summarize
from evalops.stats import bootstrap_ci, min_detectable_effect, paired_bootstrap, wilson


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    vals = [0.0, 1.0] * 20
    a, b = bootstrap_ci(vals), bootstrap_ci(vals)
    assert a == b and a[1] < a[0] < a[2]
    assert bootstrap_ci([]) is None and bootstrap_ci([0.7]) == (0.7, 0.7, 0.7)


def test_paired_bootstrap_sees_a_consistent_small_drop_that_unpaired_noise_would_hide():
    rng = np.random.default_rng(1)
    base = list(rng.uniform(0.2, 1.0, 40))                  # items differ a lot in difficulty
    cand = [b - 0.05 for b in base]                          # but the candidate is consistently 0.05 worse
    r = paired_bootstrap(cand, base)
    assert r["delta"] == pytest.approx(-0.05) and r["hi"] < 0


def test_paired_bootstrap_ignores_missing_values_and_handles_empty():
    assert paired_bootstrap([None, 1.0], [0.5, None]) is None
    assert paired_bootstrap([], []) is None


def test_wilson_and_mde():
    p, lo, hi = wilson(39, 42)
    assert lo < p < hi <= 1.0
    assert wilson(0, 0) is None
    assert min_detectable_effect(40, 0.3) > min_detectable_effect(400, 0.3)


def test_psi_flat_vs_shifted():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.1
    assert psi(ref, rng.normal(2, 1, 2000)) > 0.25
    assert describe_psi(0.05) == "stable" and describe_psi(0.3) == "large shift" and describe_psi(None) == "not enough data"


def test_total_variation():
    assert total_variation(["a", "b"], ["a", "b"]) == 0.0
    assert total_variation(["a"] * 10, ["b"] * 10) == 1.0
    assert total_variation([], ["a"]) is None


def results(values, metric="faithfulness", latency=100.0, cost=0.0):
    return [{"item_key": f"q{i}", "metrics": {metric: v}, "latency_ms": latency, "cost_usd": cost, "error": None}
            for i, v in enumerate(values)]


RULES = [MetricRule("faithfulness", floor=0.5)]


def test_gate_passes_identical_runs():
    base = results([0.9] * 20)
    report = compare(base, base, RULES, [])
    assert report["passed"] and report["rows"][0]["status"] == "ok"


def test_gate_fails_a_big_drop_without_needing_significance():
    report = compare(results([0.6] * 20), results([0.9] * 20), RULES, [])
    assert not report["passed"] and report["rows"][0]["status"] == "REGRESSION"


def test_gate_fails_a_small_but_consistent_drop():
    base = [0.5 + 0.02 * (i % 20) for i in range(40)]
    cand = [b - 0.04 for b in base]                          # tiny but present on every item
    report = compare(results(cand), results(base), [MetricRule("faithfulness", max_drop=0.02, hard_drop=0.2)], [])
    assert not report["passed"] and "confidence interval" in report["rows"][0]["note"]


def test_gate_tolerates_a_noisy_drop_with_a_warning():
    rng = np.random.default_rng(3)
    base = list(rng.uniform(0.4, 1.0, 20))
    cand = list(np.clip(np.array(base) + rng.normal(-0.03, 0.25, 20), 0, 1))     # mean down a bit, very noisy
    report = compare(results(cand), results(base), [MetricRule("faithfulness", max_drop=0.02, hard_drop=0.3)], [])
    assert report["passed"]
    assert report["rows"][0]["status"] in ("noisy drop", "ok")


def test_gate_enforces_absolute_floor_even_if_baseline_was_equally_bad():
    bad = results([0.3] * 20)
    report = compare(bad, bad, RULES, [])
    assert not report["passed"] and report["rows"][0]["status"] == "BELOW FLOOR"


def test_gate_refuses_when_dataset_changed():
    report = compare(results([1.0] * 12), results([1.0] * 12), RULES, [], candidate_fp="aaa", baseline_fp="bbb")
    assert not report["passed"] and "dataset changed" in report["failures"][0]


def test_gate_inconclusive_with_too_few_items_is_a_warning_not_a_pass_of_a_regression():
    report = compare(results([0.2] * 3), results([0.9] * 3), [MetricRule("faithfulness", min_pairs=10)], [])
    assert report["rows"][0]["status"] == "inconclusive" and report["warnings"]


def test_gate_latency_rule_needs_both_relative_and_absolute_increase():
    slow = compare(results([1.0] * 12, latency=400.0), results([1.0] * 12, latency=100.0), [], [OpsRule("latency_p95_ms")])
    assert not slow["passed"]
    tiny = compare(results([1.0] * 12, latency=3.0), results([1.0] * 12, latency=1.0), [], [OpsRule("latency_p95_ms")])
    assert tiny["passed"]                                    # 3x slower but only 2 ms: noise


def test_gate_fails_on_error_rate():
    cand = results([1.0] * 20)
    for r in cand[:8]:
        r["error"] = "boom"
    assert not compare(cand, results([1.0] * 20), [], [])["passed"]


def test_summarize_ignores_none_and_reports_latency_percentiles():
    rs = results([1.0, None, 0.0])
    s = summarize(rs)
    assert s["faithfulness"] == 0.5 and s["latency_p95_ms"] == 100.0 and s["n_items"] == 3


def test_default_rules_cover_the_headline_metrics():
    assert {r.name for r in DEFAULT_RULES} >= {"recall_at_k", "faithfulness", "refusal_accuracy"}
