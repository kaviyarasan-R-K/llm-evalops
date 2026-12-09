"""API keys. Two roles: 'ingest' (an app may only send traces) and 'admin' (datasets, runs, dashboards).

Keys are 256 bits of randomness, shown ONCE at creation. We store only their SHA-256 hash, so a stolen
database does not leak working keys. (A slow password hash is unnecessary for random 256-bit secrets;
it is needed for human-chosen passwords, which this service does not have.)
"""
import secrets
import threading
import time

from .model import Principal
from .util import sha256_hex

KEY_PREFIX = "ek_"
MIN_BOOTSTRAP_KEY_CHARS = 32


class RateLimited(Exception):
    def __init__(self, retry_after: float):
        super().__init__("rate limited")
        self.retry_after = retry_after


def generate_key():
    """Returns (plain_key, prefix, key_hash). Show plain_key to the user once; store prefix and hash."""
    plain = KEY_PREFIX + secrets.token_urlsafe(32)
    return plain, plain[:10], sha256_hex(plain)


def hash_key(plain: str) -> str:
    return sha256_hex(plain)


def parse_bearer(header: str | None) -> str | None:
    if not header:
        return None
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return None
    return parts[1].strip()


def authenticate(store, header: str | None) -> Principal | None:
    token = parse_bearer(header)
    if token is None:
        return None
    row = store.find_api_key(hash_key(token))
    if row is None:
        return None
    return Principal(project_id=row["project_id"], role=row["role"], key_id=row["id"])


def bootstrap(store, admin_key: str, project_name: str = "default") -> str | None:
    """Make sure a project and an admin key exist at start-up, so a fresh deployment is usable without a shell.
    Idempotent. Returns the project id, or None when no bootstrap key is configured."""
    if not admin_key:
        return None
    if len(admin_key) < MIN_BOOTSTRAP_KEY_CHARS:
        raise ValueError(f"EVALOPS_BOOTSTRAP_ADMIN_KEY must be at least {MIN_BOOTSTRAP_KEY_CHARS} characters "
                         "(generate one with: python -c \"import secrets;print('ek_'+secrets.token_urlsafe(32))\")")
    pid = store.create_project(project_name)
    digest = hash_key(admin_key)
    if store.find_api_key(digest) is None:
        store.add_api_key(pid, digest, admin_key[:10], "admin", "bootstrap")
    return pid


class IngestLimiter:
    """Token bucket per API key: a buggy client in a retry loop cannot flood the database."""

    def __init__(self, capacity: float, refill_per_sec: float, clock=time.monotonic):
        self.capacity, self.refill, self.clock = float(capacity), float(refill_per_sec), clock
        self._buckets: dict = {}
        self._lock = threading.Lock()

    def check(self, key_id: str, cost: float = 1.0) -> None:
        with self._lock:
            tokens, last = self._buckets.get(key_id, (self.capacity, self.clock()))
            now = self.clock()
            tokens = min(self.capacity, tokens + (now - last) * self.refill)
            if tokens >= cost:
                self._buckets[key_id] = (tokens - cost, now)
                return
            self._buckets[key_id] = (tokens, now)
            raise RateLimited((cost - tokens) / self.refill)
