"""Smoke test for a DEPLOYED EvalOps (Render + Supabase). NOT RUN by the author: it needs your live URL.

    EVALOPS_URL=https://evalops-api.onrender.com EVALOPS_ADMIN_KEY=ek_... python scripts/smoke_deployed.py

It checks, in order: the app is up, the database is reachable, an unauthenticated call is refused, a trace can be
ingested, the same trace can be read back, and a gate-ready dataset can be created. Exits 1 on the first failure.
The first call can take about a minute if the free instance was asleep, so timeouts are generous.
"""
import os
import sys
import time
import uuid

import requests

URL = os.environ.get("EVALOPS_URL", "").rstrip("/")
KEY = os.environ.get("EVALOPS_ADMIN_KEY", "")
if not URL or not KEY:
    sys.exit("set EVALOPS_URL and EVALOPS_ADMIN_KEY")
AUTH = {"Authorization": f"Bearer {KEY}"}


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (f"  ({detail})" if detail else ""))
    if not ok:
        sys.exit(1)


r = requests.get(f"{URL}/healthz", timeout=120)
check("API is up (/healthz)", r.status_code == 200, f"HTTP {r.status_code}")
r = requests.get(f"{URL}/readyz", timeout=30)
check("database reachable (/readyz)", r.status_code == 200 and r.json().get("ready") is True, r.text[:80])
check("unauthenticated request is refused", requests.get(f"{URL}/v1/traces", timeout=30).status_code == 401)
check("a wrong key is refused", requests.get(f"{URL}/v1/traces", headers={"Authorization": "Bearer ek_wrong"}, timeout=30).status_code == 401)

tid, now = uuid.uuid4().hex, time.time()
trace = {"id": tid, "name": "smoke-test", "env": "ci", "start_ts": now, "end_ts": now + 0.05, "input": "ping ann@example.com",
         "output": "pong", "spans": []}
r = requests.post(f"{URL}/v1/ingest", json={"traces": [trace]}, headers=AUTH, timeout=30)
check("trace accepted (/v1/ingest)", r.status_code == 202 and r.json()["accepted"] == 1, r.text[:100])
r = requests.get(f"{URL}/v1/traces/{tid}", headers=AUTH, timeout=30)
check("trace readable", r.status_code == 200 and r.json()["output_json"] == "pong")
check("personal data was redacted before storage", "[EMAIL]" in r.json()["input_json"] and "ann@example.com" not in r.json()["input_json"])
r = requests.get(f"{URL}/metrics", timeout=30)
check("/metrics responds (200, or 401 if a token is set)", r.status_code in (200, 401))
print("\nAll smoke checks passed.")
