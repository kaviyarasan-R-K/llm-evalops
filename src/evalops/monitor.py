"""Production monitoring: compare the last hour with the day before and raise alerts.

An alert system fails in two ways: it misses a real problem, or it cries wolf until everybody mutes it.
So every rule here has a minimum sample size (no alert from 3 requests), and a cooldown (the same alert
does not repeat every minute). One rule watches for SILENCE: no traffic at all is often the worst outage.
"""
from dataclasses import dataclass, field

from .drift import describe_psi, psi
from .util import mean, percentile


@dataclass
class AlertConfig:
    min_n: int = 20
    error_rate_max: float = 0.05
    latency_p95_ms_max: float | None = None          # absolute ceiling; leave None to use only the ratio below
    latency_ratio_max: float = 1.5                    # p95 now vs the reference period
    cost_per_hour_max: float | None = None
    score_drop_max: float = 0.10                      # absolute drop of a score mean vs the reference period
    psi_max: float = 0.25
    cooldown_s: float = 1800.0
    tracked_scores: tuple = ("faithfulness", "answer_relevance", "refused")


@dataclass
class Alert:
    rule: str
    severity: str
    value: float | None
    threshold: float | None
    message: str


def window_stats(rows, scores: dict | None = None, span_s: float = 3600.0) -> dict:
    """Numbers for one time window. `rows` are trace_window() rows; `scores` maps name -> [values]."""
    n = len(rows)
    lat = [r["latency_ms"] for r in rows]
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    out = {
        "n": n,
        "error_rate": (sum(1 for r in rows if r["status"] == "error") / n) if n else None,
        "latency_p50_ms": percentile(lat, 50), "latency_p95_ms": percentile(lat, 95),
        "latencies": lat,
        "cost_total": sum(costs) if costs else 0.0,
        "cost_per_hour": (sum(costs) / (span_s / 3600.0)) if costs else 0.0,
        "tokens": sum(r["tokens_in"] + r["tokens_out"] for r in rows),
        "scores": {}, "score_values": {},
    }
    for name, values in (scores or {}).items():
        out["scores"][name] = mean(values)
        out["score_values"][name] = values
    return out


def evaluate_alerts(cur: dict, ref: dict | None, cfg: AlertConfig | None = None) -> list[Alert]:
    cfg = cfg or AlertConfig()
    alerts: list[Alert] = []
    ref_ok = bool(ref) and ref["n"] >= cfg.min_n

    if cur["n"] == 0 and ref_ok:
        alerts.append(Alert("no_traffic", "critical", 0, None,
                            f"no requests in the window, but the reference period had {ref['n']}: is the app (or the SDK) down?"))
        return alerts
    if cur["n"] < cfg.min_n:
        return alerts                                  # too little data to say anything

    if cur["error_rate"] is not None and cur["error_rate"] > cfg.error_rate_max:
        alerts.append(Alert("error_rate", "critical", cur["error_rate"], cfg.error_rate_max,
                            f"error rate {cur['error_rate']:.1%} exceeds {cfg.error_rate_max:.1%}"))
    p95 = cur["latency_p95_ms"]
    if cfg.latency_p95_ms_max is not None and p95 is not None and p95 > cfg.latency_p95_ms_max:
        alerts.append(Alert("latency_p95_abs", "warning", p95, cfg.latency_p95_ms_max,
                            f"p95 latency {p95:.0f} ms exceeds {cfg.latency_p95_ms_max:.0f} ms"))
    if ref_ok and p95 is not None and ref["latency_p95_ms"]:
        ratio = p95 / ref["latency_p95_ms"]
        if ratio > cfg.latency_ratio_max:
            alerts.append(Alert("latency_p95_ratio", "warning", ratio, cfg.latency_ratio_max,
                                f"p95 latency is {ratio:.1f}x the reference period ({ref['latency_p95_ms']:.0f} ms)"))
    if cfg.cost_per_hour_max is not None and cur["cost_per_hour"] > cfg.cost_per_hour_max:
        alerts.append(Alert("cost_per_hour", "warning", cur["cost_per_hour"], cfg.cost_per_hour_max,
                            f"spend ${cur['cost_per_hour']:.2f}/hour exceeds ${cfg.cost_per_hour_max:.2f}/hour"))
    if ref_ok:
        for name in cfg.tracked_scores:
            c, r = cur["scores"].get(name), ref["scores"].get(name)
            cv, rv = cur["score_values"].get(name, []), ref["score_values"].get(name, [])
            if c is None or r is None or len(cv) < cfg.min_n or len(rv) < cfg.min_n:
                continue
            if abs(c - r) > cfg.score_drop_max and name != "refused":
                if c < r:
                    alerts.append(Alert(f"score_drop:{name}", "critical", c - r, -cfg.score_drop_max,
                                        f"{name} fell from {r:.2f} to {c:.2f}"))
            if name == "refused" and c - r > cfg.score_drop_max:       # refusals RISING is the bad direction
                alerts.append(Alert("refusal_spike", "warning", c - r, cfg.score_drop_max,
                                    f"refusal rate rose from {r:.0%} to {c:.0%}: users may be asking things the corpus lacks"))
            drift = psi(rv, cv)
            if drift is not None and drift > cfg.psi_max and name != "refused":
                alerts.append(Alert(f"score_drift:{name}", "warning", drift, cfg.psi_max,
                                    f"{name} distribution shifted (PSI {drift:.2f}, {describe_psi(drift)})"))
        d = psi(ref["latencies"], cur["latencies"])
        if d is not None and d > cfg.psi_max:
            alerts.append(Alert("latency_drift", "warning", d, cfg.psi_max,
                                f"latency distribution shifted (PSI {d:.2f}, {describe_psi(d)})"))
    return alerts


def collect_window(store, project_id: str, start: float, end: float, names, env: str | None = "prod") -> dict:
    rows = store.trace_window(project_id, start, end, env=env)
    scores = {n: [r["value"] for r in store.score_window(project_id, n, start, end)] for n in names}
    return window_stats(rows, scores, span_s=max(1.0, end - start))


def run_monitor(store, project_id: str, now: float, window_s: float = 3600.0, ref_s: float = 86400.0,
                cfg: AlertConfig | None = None, persist: bool = True) -> dict:
    """Compute current and reference windows, evaluate rules, store new alerts (respecting the cooldown)."""
    cfg = cfg or AlertConfig()
    cur = collect_window(store, project_id, now - window_s, now, cfg.tracked_scores)
    ref = collect_window(store, project_id, now - window_s - ref_s, now - window_s, cfg.tracked_scores)
    fired, suppressed = [], []
    for alert in evaluate_alerts(cur, ref, cfg):
        last = store.last_alert_ts(project_id, alert.rule)
        if last is not None and now - last < cfg.cooldown_s:
            suppressed.append(alert)
            continue
        if persist:
            store.add_alert(project_id, alert.rule, alert.severity, alert.value, alert.threshold, alert.message)
        fired.append(alert)
    brief = lambda w: {k: v for k, v in w.items() if k not in ("latencies", "score_values")}   # noqa: E731
    return {"fired": fired, "suppressed": suppressed, "current": brief(cur), "reference": brief(ref)}
