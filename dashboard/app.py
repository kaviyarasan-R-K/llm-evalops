"""EvalOps dashboard (Streamlit). NOT RUN by the author: Streamlit is not installed in the build sandbox.
Streamlit calls are written from memory of its documentation (UNVERIFIED API): if one fails, the traceback
names the line. Everything the page shows comes from the API, so the dashboard holds no data and no secrets.
"""
import os
import time

import pandas as pd
import requests
import streamlit as st

API = os.environ.get("EVALOPS_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="EvalOps", page_icon="📈", layout="wide")


def call(method, path, **kw):
    headers = {"Authorization": f"Bearer {st.session_state.get('key', '')}"}
    # The first request after the free host slept can take about a minute: be patient.
    resp = requests.request(method, API + path, headers=headers, timeout=90, **kw)
    if resp.status_code == 401:
        st.error("The API rejected this key.")
        st.stop()
    resp.raise_for_status()
    return resp.json() if "json" in resp.headers.get("content-type", "") else resp.text


with st.sidebar:
    st.title("EvalOps")
    st.text_input("Admin API key", type="password", key="key")
    page = st.radio("Page", ["Overview", "Traces", "Evaluation runs", "Compare runs", "Datasets", "Alerts"])
    st.caption(f"API: {API}")

if not st.session_state.get("key"):
    st.info("Paste an admin API key in the sidebar to begin.")
    st.stop()

if page == "Overview":
    hours = st.select_slider("Window (hours)", [1, 6, 24, 72, 168], value=24)
    ov = call("GET", "/v1/overview", params={"hours": hours})
    c = st.columns(5)
    c[0].metric("Requests", ov["n"])
    c[1].metric("Error rate", f"{(ov['error_rate'] or 0):.1%}")
    c[2].metric("p50 latency", f"{ov['latency_p50_ms'] or 0:.0f} ms")
    c[3].metric("p95 latency", f"{ov['latency_p95_ms'] or 0:.0f} ms")
    c[4].metric("Cost", f"${ov['cost_total']:.4f}")
    st.subheader("Quality scores (online evaluation)")
    scores = {k: v for k, v in ov["scores"].items() if v is not None}
    if scores:
        st.bar_chart(pd.Series(scores))
    else:
        st.caption("No scores yet: the worker scores new traces every few minutes.")
    rows = call("GET", "/v1/traces", params={"limit": 500, "since": time.time() - hours * 3600})
    if rows:
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["start_ts"], unit="s")
        st.subheader("Latency (ms)")
        st.line_chart(df.set_index("time")["latency_ms"])

elif page == "Traces":
    f1, f2 = st.columns(2)
    status = f1.selectbox("Status", ["", "ok", "error"])
    env = f2.selectbox("Environment", ["", "prod", "ci", "eval"])
    params = {"limit": 100, **({"status": status} if status else {}), **({"env": env} if env else {})}
    rows = call("GET", "/v1/traces", params=params)
    if rows:
        df = pd.DataFrame(rows)[["start_ts", "name", "status", "latency_ms", "tokens_in", "tokens_out", "cost_usd", "id"]]
        df["start_ts"] = pd.to_datetime(df["start_ts"], unit="s")
        st.dataframe(df, use_container_width=True)
        pick = st.selectbox("Open a trace", [""] + list(df["id"]))
        if pick:
            t = call("GET", f"/v1/traces/{pick}")
            st.write("**Input**", t["input_json"])
            st.write("**Output**", t["output_json"])
            st.write("**Scores**", t["scores"])
            spans = pd.DataFrame(t["spans"])
            if not spans.empty:
                spans["offset_ms"] = (spans["start_ts"] - t["start_ts"]) * 1000
                st.write("**Spans** (waterfall: offset and duration)")
                st.dataframe(spans[["name", "kind", "offset_ms", "latency_ms", "model", "tokens_in", "tokens_out", "status"]],
                             use_container_width=True)
    else:
        st.caption("No traces match.")

elif page == "Evaluation runs":
    runs = call("GET", "/v1/eval-runs")
    if runs:
        st.dataframe(pd.DataFrame([{
            "created": pd.to_datetime(r["created_at"], unit="s"), "name": r["name"], "target": r["target"],
            "status": r["status"], "dataset": f"{r['dataset_name']} v{r['dataset_version']}", "id": r["id"],
            **{k: round(v, 3) for k, v in (r["summary"] or {}).items() if isinstance(v, float)}} for r in runs]),
            use_container_width=True)
    with st.expander("Start a new run"):
        ds = [d["name"] for d in call("GET", "/v1/datasets")]
        with st.form("new_run"):
            dataset = st.selectbox("Dataset", sorted(set(ds)) or [""])
            target = st.text_input("Target", "demo:v1")
            name = st.text_input("Name")
            judge = st.checkbox("Also grade with the LLM judge")
            if st.form_submit_button("Queue run"):
                st.success(call("POST", "/v1/eval-runs", json={"dataset": dataset, "target": target, "name": name,
                                                              "judge": judge}))

elif page == "Compare runs":
    runs = [r for r in call("GET", "/v1/eval-runs") if r["status"] == "done"]
    labels = {f"{r['name'] or r['target']} · {r['id'][:8]}": r["id"] for r in runs}
    if len(labels) < 2:
        st.caption("Need two finished runs.")
    else:
        a = st.selectbox("Candidate", list(labels))
        b = st.selectbox("Baseline", list(labels), index=min(1, len(labels) - 1))
        if st.button("Run the gate"):
            report = call("GET", f"/v1/eval-runs/{labels[a]}/compare/{labels[b]}")
            (st.success if report["passed"] else st.error)("PASSED" if report["passed"] else "FAILED")
            st.dataframe(pd.DataFrame(report["rows"]), use_container_width=True)
            for f in report["failures"]:
                st.write("❌", f)
            st.write("Where answers went wrong:", report["diagnosis"])
            st.dataframe(pd.DataFrame(report["worst_items"]), use_container_width=True)

elif page == "Datasets":
    st.dataframe(pd.DataFrame(call("GET", "/v1/datasets")), use_container_width=True)

elif page == "Alerts":
    if st.button("Check alert rules now"):
        st.json(call("POST", "/v1/monitor/run"))
    alerts = call("GET", "/v1/alerts")
    if alerts:
        df = pd.DataFrame(alerts)
        df["created_at"] = pd.to_datetime(df["created_at"], unit="s")
        st.dataframe(df[["created_at", "severity", "rule", "message"]], use_container_width=True)
    else:
        st.caption("No alerts. Quiet is good.")
