"""The background worker: runs evaluation jobs and the periodic maintenance (online scoring, alerts, retention).

Why a job queue instead of running an evaluation inside the HTTP request? An evaluation takes minutes;
a web request must answer in seconds, and a host restart would lose a run that lived only in memory.
The queue lives in the database, so a restarted worker simply resumes.

Two ways to run it:
  * `evalops worker`            a separate process (on Render: a Background Worker service, paid plan)
  * EVALOPS_INLINE_WORKER=1     a thread inside the API process (works on a single free Web Service)
"""
import logging
import threading
import time

log = logging.getLogger("evalops.worker")


class Worker:
    def __init__(self, service, name: str = "worker", stale_after_s: float = 1800.0, clock=time.time):
        self.service, self.store, self.name = service, service.store, name
        self.stale_after_s, self.clock = stale_after_s, clock
        self._last_maint: dict = {}
        self._last_purge: dict = {}

    def run_once(self) -> bool:
        """Process one job if there is one. Returns True if a job was handled."""
        job = self.store.claim_job(self.name)
        if job is None:
            return False
        try:
            result = self._handle(job)
            self.store.finish_job(job["id"], "done", result)
        except Exception as exc:                                  # noqa: BLE001 a bad job must not kill the worker
            log.exception("job %s failed", job["id"])
            self.store.finish_job(job["id"], "failed", error=f"{type(exc).__name__}: {exc}"[:1000])
        return True

    def _handle(self, job):
        kind, pid, payload = job["kind"], job["project_id"], job["payload"]
        if kind == "eval_run":
            return self.service.execute_eval_run(pid, payload["run_id"])
        if kind == "online_eval":
            return self.service.online_eval(pid)
        if kind == "monitor":
            return {"fired": [a.rule for a in self.service.monitor(pid)["fired"]]}
        if kind == "purge":
            return {"deleted": self.service.purge(pid)}
        raise ValueError(f"unknown job kind '{kind}'")

    def maintenance(self) -> dict:
        """Every maintenance_interval seconds per project: score new traces and check the alert rules.
        Retention runs every 6 hours. Returns what happened (useful in tests)."""
        now, did = self.clock(), {}
        interval = self.service.settings.maintenance_interval_s
        for project in self.store.list_projects():
            pid = project["id"]
            if now - self._last_maint.get(pid, 0) >= interval:
                self._last_maint[pid] = now
                scored = self.service.online_eval(pid)
                alerts = self.service.monitor(pid)["fired"]
                did[pid] = {"scored": scored["scored"], "alerts": [a.rule for a in alerts]}
            if now - self._last_purge.get(pid, 0) >= 6 * 3600:
                self._last_purge[pid] = now
                did.setdefault(pid, {})["purged"] = self.service.purge(pid)
        return did

    def run_forever(self, stop: threading.Event, poll_s: float = 2.0) -> None:
        log.info("worker %s started", self.name)
        while not stop.is_set():
            try:
                self.store.recover_stale_jobs(self.clock() - self.stale_after_s)
                busy = self.run_once()
                self.maintenance()
            except Exception:                                     # noqa: BLE001 keep the loop alive no matter what
                log.exception("worker loop error")
                busy = False
            if not busy:
                stop.wait(poll_s)


def start_inline(service, name: str = "inline"):
    """Start the worker as a daemon thread. Returns (thread, stop_event)."""
    stop = threading.Event()
    thread = threading.Thread(target=Worker(service, name).run_forever, args=(stop,), name="evalops-worker", daemon=True)
    thread.start()
    return thread, stop
