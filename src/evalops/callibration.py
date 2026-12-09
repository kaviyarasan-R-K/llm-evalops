"""Is the LLM judge any good? Compare it with human labels.

You label ~30-100 answers yourself (1 = good, 0 = bad) and run the judge on the same answers. Then:
  agreement  how often judge and human say the same thing
  kappa      agreement corrected for luck (0 = no better than chance, 1 = perfect). Rules of thumb:
             above 0.6 usable, 0.4 to 0.6 weak (use for trends only), below 0.4 do not trust
A judge you have not measured is a random number generator with a confident voice.
"""
from .stats import wilson


def _kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    if n == 0:
        return None
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def calibrate(pairs, judge_threshold: float = 0.5, human_threshold: float = 0.5):
    """pairs: [{"human": 0/1 (or 0..1), "judge": 0..1}, ...]. Judge 'good' means score >= judge_threshold."""
    tp = fp = fn = tn = 0
    for p in pairs:
        human_good = p["human"] >= human_threshold
        judge_good = p["judge"] >= judge_threshold
        if human_good and judge_good:
            tp += 1
        elif judge_good and not human_good:
            fp += 1                                  # judge was too generous
        elif human_good and not judge_good:
            fn += 1                                  # judge was too harsh
        else:
            tn += 1
    n = tp + fp + fn + tn
    kappa = _kappa(tp, fp, fn, tn)
    agree = wilson(tp + tn, n)
    if n < 30:
        verdict = "too few labels: collect at least 30 before trusting any number here"
    elif kappa is None or kappa < 0.4:
        verdict = "DO NOT TRUST this judge: fix the rubric or the model, then re-check"
    elif kappa < 0.6:
        verdict = "weak: use for trends only, never as a pass/fail gate"
    else:
        verdict = "usable as a gate (keep re-checking as the app changes)"
    return {
        "n": n, "agreement": (agree[0] if agree else None),
        "agreement_ci": ((agree[1], agree[2]) if agree else None), "kappa": kappa,
        "confusion": {"both_good": tp, "judge_too_generous": fp, "judge_too_harsh": fn, "both_bad": tn},
        "verdict": verdict,
    }


def best_threshold(pairs, grid=None):
    """Which judge cut-off agrees best with the humans? (Do not tune it on the same labels you report;
    keep some labels aside.)"""
    grid = grid or [0.25, 0.5, 0.75]
    scored = [(calibrate(pairs, judge_threshold=t)["kappa"] or -1.0, t) for t in grid]
    kappa, thr = max(scored)
    return {"threshold": thr, "kappa": kappa}
