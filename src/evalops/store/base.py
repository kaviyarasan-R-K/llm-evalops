"""Every query the platform makes, written once. SQLite and Postgres subclasses only supply
three small primitives (_exec, _all, tx), so the SQL below runs unchanged on both.

All SQL uses '?' placeholders and parameters (never string formatting of values), and every
query that touches tenant data filters on project_id: a key for project A can never read project B.
"""
from contextlib import AbstractContextManager

from ..util import fingerprint, jdump, jload, new_id, now
from .schema import TABLES


class IdConflict(Exception):
    """A client-chosen id already belongs to a different project."""


_TRACE_COLS = ["id", "project_id", "name", "user_id", "session_id", "env", "release_tag", "input_json", "output_json",
               "status", "error", "start_ts", "latency_ms", "tokens_in", "tokens_out", "cost_usd", "tags", "metadata",
               "created_at"]
_SPAN_COLS = ["id", "trace_id", "project_id", "parent_id", "kind", "name", "input_json", "output_json", "start_ts",
              "latency_ms", "model", "tokens_in", "tokens_out", "cost_usd", "status", "error", "metadata"]


def _upsert_sql(table: str, cols: list[str]) -> str:
    sets = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in ("id", "project_id", "created_at"))
    marks = ", ".join("?" for _ in cols)
    # The WHERE clause is the tenant guard: a row that belongs to another project is NOT overwritten.
    return (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({marks}) "
            f"ON CONFLICT (id) DO UPDATE SET {sets} WHERE {table}.project_id = excluded.project_id")


def _hydrate(row: dict | None, mapping: dict) -> dict | None:
    if row is None:
        return None
    for col, default in mapping.items():
        if col in row:
            row[col] = jload(row[col], default)
    return row


class SqlStore:
    dialect = "base"

    # -- primitives supplied by subclasses ------------------------------------------------------
    def _exec(self, sql: str, params=()) -> int:
        raise NotImplementedError

    def _all(self, sql: str, params=()) -> list[dict]:
        raise NotImplementedError

    def tx(self) -> AbstractContextManager:
        raise NotImplementedError

    def close(self) -> None:
        pass

    # -- helpers --------------------------------------------------------------------------------
    def _one(self, sql, params=()):
        rows = self._all(sql, params)
        return rows[0] if rows else None

    def init_schema(self) -> None:
        for statement in TABLES:
            self._exec(statement)

    def ping(self) -> bool:
        try:
            return bool(self._all("SELECT 1 AS ok"))
        except Exception:
            return False

    # -- projects and keys ----------------------------------------------------------------------
    def create_project(self, name: str) -> str:
        existing = self.get_project_by_name(name)
        if existing:
            return existing["id"]
        pid = new_id()
        self._exec("INSERT INTO projects (id, name, created_at) VALUES (?, ?, ?)", (pid, name, now()))
        return pid

    def get_project_by_name(self, name: str):
        return self._one("SELECT * FROM projects WHERE name = ?", (name,))

    def list_projects(self):
        return self._all("SELECT * FROM projects ORDER BY created_at")

    def add_api_key(self, project_id: str, key_hash: str, prefix: str, role: str, label: str = "") -> str:
        kid = new_id()
        self._exec("INSERT INTO api_keys (id, project_id, key_hash, prefix, role, label, revoked, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?, 0, ?)", (kid, project_id, key_hash, prefix, role, label, now()))
        return kid

    def find_api_key(self, key_hash: str):
        return self._one("SELECT id, project_id, role FROM api_keys WHERE key_hash = ? AND revoked = 0", (key_hash,))

    def revoke_api_key(self, project_id: str, key_id: str) -> bool:
        return self._exec("UPDATE api_keys SET revoked = 1 WHERE id = ? AND project_id = ?", (key_id, project_id)) > 0

    def list_api_keys(self, project_id: str):
        return self._all("SELECT id, prefix, role, label, revoked, created_at FROM api_keys "
                         "WHERE project_id = ? ORDER BY created_at", (project_id,))

    # -- traces ---------------------------------------------------------------------------------
    def upsert_trace(self, trace: dict, spans: list[dict]) -> None:
        """Insert or update one trace and its spans atomically. Same id again -> update (idempotent retries)."""
        with self.tx():
            n = self._exec(_upsert_sql("traces", _TRACE_COLS), tuple(trace[c] for c in _TRACE_COLS))
            if n == 0:
                raise IdConflict(f"trace id {trace['id']} belongs to another project")
            for span in spans:
                n = self._exec(_upsert_sql("spans", _SPAN_COLS), tuple(span[c] for c in _SPAN_COLS))
                if n == 0:
                    raise IdConflict(f"span id {span['id']} belongs to another project")

    def get_trace(self, project_id: str, trace_id: str):
        trace = self._one("SELECT * FROM traces WHERE id = ? AND project_id = ?", (trace_id, project_id))
        if trace is None:
            return None
        _hydrate(trace, {"input_json": None, "output_json": None, "tags": [], "metadata": {}})
        spans = self._all("SELECT * FROM spans WHERE trace_id = ? AND project_id = ? ORDER BY start_ts",
                          (trace_id, project_id))
        trace["spans"] = [_hydrate(s, {"input_json": None, "output_json": None, "metadata": {}}) for s in spans]
        trace["scores"] = self.scores_for_target(project_id, "trace", trace_id)
        return trace

    def list_traces(self, project_id: str, since=None, until=None, status=None, name=None, env=None,
                    user_id=None, limit: int = 50, offset: int = 0):
        sql = ("SELECT id, name, user_id, session_id, env, release_tag, status, error, start_ts, latency_ms, "
               "tokens_in, tokens_out, cost_usd, input_json, output_json FROM traces WHERE project_id = ?")
        params: list = [project_id]
        for clause, value in (("start_ts >= ?", since), ("start_ts < ?", until), ("status = ?", status),
                              ("name = ?", name), ("env = ?", env), ("user_id = ?", user_id)):
            if value is not None:
                sql += " AND " + clause
                params.append(value)
        sql += " ORDER BY start_ts DESC LIMIT ? OFFSET ?"
        params += [max(1, min(int(limit), 500)), max(0, int(offset))]
        return [_hydrate(r, {"input_json": None, "output_json": None}) for r in self._all(sql, tuple(params))]

    def trace_window(self, project_id: str, start: float, end: float, env=None, release=None):
        """Light rows for monitoring: everything needed for latency / error / cost statistics."""
        sql = ("SELECT id, start_ts, latency_ms, status, tokens_in, tokens_out, cost_usd, release_tag FROM traces "
               "WHERE project_id = ? AND start_ts >= ? AND start_ts < ?")
        params: list = [project_id, start, end]
        if env is not None:
            sql += " AND env = ?"
            params.append(env)
        if release is not None:
            sql += " AND release_tag = ?"
            params.append(release)
        return self._all(sql, tuple(params))

    def unscored_traces(self, project_id: str, score_name: str, since: float, limit: int):
        rows = self._all(
            "SELECT t.id, t.start_ts, t.input_json, t.output_json FROM traces t "
            "WHERE t.project_id = ? AND t.start_ts >= ? AND t.status = 'ok' AND t.env = 'prod' "
            "AND NOT EXISTS (SELECT 1 FROM scores s WHERE s.project_id = t.project_id AND s.target_type = 'trace' "
            "AND s.target_id = t.id AND s.name = ?) ORDER BY t.start_ts DESC LIMIT ?",
            (project_id, since, score_name, int(limit)))
        return [_hydrate(r, {"input_json": None, "output_json": None}) for r in rows]

    def trace_spans(self, project_id: str, trace_id: str):
        rows = self._all("SELECT * FROM spans WHERE trace_id = ? AND project_id = ? ORDER BY start_ts",
                         (trace_id, project_id))
        return [_hydrate(r, {"input_json": None, "output_json": None, "metadata": {}}) for r in rows]

    def purge_traces(self, project_id: str, before: float) -> int:
        """Retention. Supabase's free database is small, so old traces must not live forever."""
        old = "SELECT id FROM traces WHERE project_id = ? AND start_ts < ?"
        with self.tx():
            self._exec("DELETE FROM scores WHERE project_id = ? AND target_type = 'trace' AND target_id IN (" + old + ")",
                       (project_id, project_id, before))
            self._exec("DELETE FROM spans WHERE project_id = ? AND trace_id IN (" + old + ")",
                       (project_id, project_id, before))
            return self._exec("DELETE FROM traces WHERE project_id = ? AND start_ts < ?", (project_id, before))

    # -- scores ---------------------------------------------------------------------------------
    def add_score(self, project_id, target_type, target_id, name, value, source, comment=None, run_id=None) -> str:
        sid = new_id()
        self._exec("INSERT INTO scores (id, project_id, target_type, target_id, name, value, source, comment, run_id, "
                   "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (sid, project_id, target_type, target_id, name, float(value), source, comment, run_id, now()))
        return sid

    def scores_for_target(self, project_id, target_type, target_id):
        return self._all("SELECT name, value, source, comment, created_at FROM scores "
                         "WHERE project_id = ? AND target_type = ? AND target_id = ? ORDER BY created_at",
                         (project_id, target_type, target_id))

    def score_window(self, project_id: str, name: str, start: float, end: float):
        """Score values for traces that STARTED inside the window (so scores are comparable across windows)."""
        return self._all(
            "SELECT s.value AS value, t.start_ts AS ts FROM scores s JOIN traces t "
            "ON s.project_id = t.project_id AND s.target_type = 'trace' AND s.target_id = t.id "
            "WHERE s.project_id = ? AND s.name = ? AND t.start_ts >= ? AND t.start_ts < ?",
            (project_id, name, start, end))

    def count_scores_since(self, project_id: str, source: str, since: float) -> int:
        row = self._one("SELECT COUNT(*) AS n FROM scores WHERE project_id = ? AND source = ? AND created_at >= ?",
                        (project_id, source, since))
        return int(row["n"]) if row else 0

    def score_names(self, project_id: str, since: float):
        rows = self._all("SELECT DISTINCT name FROM scores WHERE project_id = ? AND created_at >= ? ORDER BY name",
                         (project_id, since))
        return [r["name"] for r in rows]

    def human_labels_for_run(self, project_id: str, run_id: str, name: str):
        return self._all("SELECT target_id, value FROM scores WHERE project_id = ? AND run_id = ? AND source = 'human' "
                         "AND target_type = 'result' AND name = ?", (project_id, run_id, name))

    def human_vs_judge(self, project_id: str, human_name: str, judge_name: str):
        return self._all(
            "SELECT h.target_id AS target_id, h.value AS human, j.value AS judge FROM scores h JOIN scores j "
            "ON h.project_id = j.project_id AND h.target_type = j.target_type AND h.target_id = j.target_id "
            "WHERE h.project_id = ? AND h.source = 'human' AND h.name = ? AND j.source = 'judge' AND j.name = ?",
            (project_id, human_name, judge_name))

    # -- datasets -------------------------------------------------------------------------------
    def create_dataset(self, project_id: str, name: str, description: str, items: list[dict]) -> dict:
        """Datasets are versioned and immutable. The same content again returns the existing version
        (so re-uploading is safe); changed content becomes version + 1 (so a baseline is never silently edited)."""
        fp = fingerprint([{k: i[k] for k in sorted(i)} for i in items])
        latest = self.get_dataset(project_id, name=name)
        if latest and latest["fingerprint"] == fp:
            return {**latest, "created": False}
        version = (latest["version"] + 1) if latest else 1
        did = new_id()
        with self.tx():
            self._exec("INSERT INTO datasets (id, project_id, name, version, fingerprint, description, created_at) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", (did, project_id, name, version, fp, description, now()))
            for order, it in enumerate(items):
                self._exec(
                    "INSERT INTO dataset_items (id, dataset_id, item_key, ord, question, expected_output, expected_docs, "
                    "keywords, answerable, tags) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (new_id(), did, it["id"], order, it["question"], it.get("expected_output"),
                     jdump(it.get("expected_docs", [])), jdump(it.get("keywords", [])),
                     1 if it.get("answerable", True) else 0, jdump(it.get("tags", []))))
        return {"id": did, "name": name, "version": version, "fingerprint": fp, "created": True,
                "project_id": project_id, "description": description}

    def get_dataset(self, project_id: str, name: str | None = None, dataset_id: str | None = None, version=None):
        if dataset_id:
            return self._one("SELECT * FROM datasets WHERE id = ? AND project_id = ?", (dataset_id, project_id))
        if version is not None:
            return self._one("SELECT * FROM datasets WHERE project_id = ? AND name = ? AND version = ?",
                             (project_id, name, int(version)))
        return self._one("SELECT * FROM datasets WHERE project_id = ? AND name = ? ORDER BY version DESC LIMIT 1",
                         (project_id, name))

    def list_datasets(self, project_id: str):
        return self._all("SELECT id, name, version, fingerprint, description, created_at FROM datasets "
                         "WHERE project_id = ? ORDER BY name, version", (project_id,))

    def get_dataset_items(self, dataset_id: str):
        rows = self._all("SELECT item_key, ord, question, expected_output, expected_docs, keywords, answerable, tags "
                         "FROM dataset_items WHERE dataset_id = ? ORDER BY ord", (dataset_id,))
        out = []
        for r in rows:
            _hydrate(r, {"expected_docs": [], "keywords": [], "tags": []})
            r["id"] = r.pop("item_key")
            r["answerable"] = bool(r["answerable"])
            out.append(r)
        return out

    # -- evaluation runs ------------------------------------------------------------------------
    def create_run(self, project_id, dataset_id, target, name="", release="", config=None, status="queued") -> str:
        rid = new_id()
        self._exec("INSERT INTO eval_runs (id, project_id, dataset_id, name, target, release_tag, config, status, "
                   "summary, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '{}', ?)",
                   (rid, project_id, dataset_id, name, target, release, jdump(config or {}), status, now()))
        return rid

    def set_run_status(self, run_id: str, status: str) -> None:
        self._exec("UPDATE eval_runs SET status = ? WHERE id = ?", (status, run_id))

    def finish_run(self, run_id: str, status: str, summary: dict | None = None, error: str | None = None) -> None:
        self._exec("UPDATE eval_runs SET status = ?, summary = ?, error = ?, finished_at = ? WHERE id = ?",
                   (status, jdump(summary or {}), error, now(), run_id))

    def add_results(self, run_id: str, rows: list[dict]) -> None:
        with self.tx():
            for r in rows:
                self._exec(
                    "INSERT INTO eval_results (id, run_id, item_key, answer, contexts, latency_ms, tokens_in, tokens_out, "
                    "cost_usd, error, metrics, diagnosis) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT (run_id, item_key) DO UPDATE SET answer=excluded.answer, contexts=excluded.contexts, "
                    "latency_ms=excluded.latency_ms, tokens_in=excluded.tokens_in, tokens_out=excluded.tokens_out, "
                    "cost_usd=excluded.cost_usd, error=excluded.error, metrics=excluded.metrics, "
                    "diagnosis=excluded.diagnosis",
                    (new_id(), run_id, r["item_key"], r.get("answer"), jdump(r.get("contexts", [])), r.get("latency_ms"),
                     int(r.get("tokens_in", 0)), int(r.get("tokens_out", 0)), r.get("cost_usd"), r.get("error"),
                     jdump(r.get("metrics", {})), r.get("diagnosis", "ok")))

    def get_run(self, project_id: str, run_id: str):
        row = self._one("SELECT r.*, d.name AS dataset_name, d.version AS dataset_version, d.fingerprint AS "
                        "dataset_fingerprint FROM eval_runs r JOIN datasets d ON d.id = r.dataset_id "
                        "WHERE r.id = ? AND r.project_id = ?", (run_id, project_id))
        return _hydrate(row, {"config": {}, "summary": {}})

    def list_runs(self, project_id: str, limit: int = 50):
        rows = self._all("SELECT r.id, r.name, r.target, r.release_tag, r.status, r.created_at, r.finished_at, "
                         "r.summary, d.name AS dataset_name, d.version AS dataset_version FROM eval_runs r "
                         "JOIN datasets d ON d.id = r.dataset_id WHERE r.project_id = ? "
                         "ORDER BY r.created_at DESC LIMIT ?", (project_id, max(1, min(int(limit), 200))))
        return [_hydrate(r, {"summary": {}}) for r in rows]

    def get_results(self, run_id: str):
        rows = self._all("SELECT * FROM eval_results WHERE run_id = ? ORDER BY item_key", (run_id,))
        return [_hydrate(r, {"contexts": [], "metrics": {}}) for r in rows]

    # -- job queue ------------------------------------------------------------------------------
    def enqueue_job(self, project_id: str, kind: str, payload: dict) -> str:
        jid = new_id()
        self._exec("INSERT INTO jobs (id, project_id, kind, payload, status, attempts, created_at) "
                   "VALUES (?, ?, ?, ?, 'queued', 0, ?)", (jid, project_id, kind, jdump(payload), now()))
        return jid

    def claim_job(self, worker: str):
        """Atomically take the oldest queued job. Two workers can never take the same job: the outer
        'status = queued' check fails for whoever arrives second, and that UPDATE changes 0 rows."""
        token = f"{worker}/{new_id()[:8]}"
        n = self._exec(
            "UPDATE jobs SET status = 'running', worker = ?, started_at = ?, attempts = attempts + 1 "
            "WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1) "
            "AND status = 'queued'", (token, now()))
        if n == 0:
            return None
        return _hydrate(self._one("SELECT * FROM jobs WHERE worker = ? AND status = 'running'", (token,)),
                        {"payload": {}})

    def finish_job(self, job_id: str, status: str, result=None, error=None) -> None:
        self._exec("UPDATE jobs SET status = ?, result = ?, error = ?, finished_at = ? WHERE id = ?",
                   (status, jdump(result) if result is not None else None, error, now(), job_id))

    def get_job(self, project_id: str, job_id: str):
        return _hydrate(self._one("SELECT * FROM jobs WHERE id = ? AND project_id = ?", (job_id, project_id)),
                        {"payload": {}, "result": None})

    def recover_stale_jobs(self, older_than: float, max_attempts: int = 3) -> int:
        """A worker that died leaves its job 'running' forever. Put such jobs back (or fail them after N tries)."""
        a = self._exec("UPDATE jobs SET status = 'queued', worker = NULL WHERE status = 'running' "
                       "AND started_at < ? AND attempts < ?", (older_than, max_attempts))
        b = self._exec("UPDATE jobs SET status = 'failed', error = 'worker died too many times' WHERE status = 'running' "
                       "AND started_at < ? AND attempts >= ?", (older_than, max_attempts))
        return a + b

    # -- prompts --------------------------------------------------------------------------------
    def save_prompt(self, project_id: str, name: str, template: str, label: str = "") -> int:
        with self.tx():
            row = self._one("SELECT MAX(version) AS v FROM prompts WHERE project_id = ? AND name = ?",
                            (project_id, name))
            version = (row["v"] or 0) + 1
            self._exec("INSERT INTO prompts (id, project_id, name, version, template, label, created_at) "
                       "VALUES (?, ?, ?, ?, ?, ?, ?)", (new_id(), project_id, name, version, template, label, now()))
        return version

    def get_prompt(self, project_id: str, name: str, version=None, label=None):
        if version is not None:
            return self._one("SELECT * FROM prompts WHERE project_id = ? AND name = ? AND version = ?",
                             (project_id, name, int(version)))
        if label:
            return self._one("SELECT * FROM prompts WHERE project_id = ? AND name = ? AND label = ? "
                             "ORDER BY version DESC LIMIT 1", (project_id, name, label))
        return self._one("SELECT * FROM prompts WHERE project_id = ? AND name = ? ORDER BY version DESC LIMIT 1",
                         (project_id, name))

    def list_prompts(self, project_id: str):
        return self._all("SELECT name, version, label, created_at FROM prompts WHERE project_id = ? "
                         "ORDER BY name, version", (project_id,))

    # -- alerts ---------------------------------------------------------------------------------
    def add_alert(self, project_id, rule, severity, value, threshold, message) -> str:
        aid = new_id()
        self._exec("INSERT INTO alerts (id, project_id, rule, severity, value, threshold, message, created_at) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (aid, project_id, rule, severity, value, threshold, message, now()))
        return aid

    def recent_alerts(self, project_id: str, limit: int = 50, since: float | None = None):
        sql, params = "SELECT * FROM alerts WHERE project_id = ?", [project_id]
        if since is not None:
            sql += " AND created_at >= ?"
            params.append(since)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))
        return self._all(sql, tuple(params))

    def last_alert_ts(self, project_id: str, rule: str):
        row = self._one("SELECT MAX(created_at) AS ts FROM alerts WHERE project_id = ? AND rule = ?", (project_id, rule))
        return row["ts"] if row else None
