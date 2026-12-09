"""Postgres backend (Supabase). NOT RUN by the author: no Postgres server or psycopg in the build sandbox.

What is verified: the SQL it executes is the same text the SQLite tests run (see store/base.py), and
the '?' -> '%s' translation below is unit-tested. What is NOT verified: the psycopg calls themselves
(written from the psycopg 3 / psycopg_pool documentation as I remember it: UNVERIFIED API).

Connection advice for Supabase from Render (checked against the Supabase and Render docs):
  * Render cannot make outbound IPv6 connections, and Supabase's DIRECT connection is IPv6 on the free plan.
    So use the POOLER connection string from the Supabase 'Connect' dialog.
  * Transaction pooler (port 6543) does not support prepared statements -> we set prepare_threshold=None.
  * Keep the pool small (EVALOPS_PG_POOL_MAX): clients = instances x pool size, and the free tier has few connections.
"""
import threading
from contextlib import contextmanager

from .base import SqlStore


def qmark_to_format(sql: str) -> str:
    """SQLite style '?' -> psycopg style '%s'. A literal '%' must be doubled. Our SQL never has '?' inside quotes."""
    return sql.replace("%", "%%").replace("?", "%s")


class PgStore(SqlStore):
    dialect = "postgres"

    def __init__(self, url: str, pool_max: int = 5):
        from psycopg.rows import dict_row                # lazy imports: only needed when this backend is used
        from psycopg_pool import ConnectionPool

        if "sslmode=" not in url:
            url += ("&" if "?" in url else "?") + "sslmode=require"
        self._pool = ConnectionPool(url, min_size=1, max_size=pool_max, open=True, timeout=15,
                                    kwargs={"prepare_threshold": None, "row_factory": dict_row})
        self._local = threading.local()

    def init_schema(self) -> None:
        from .schema import postgres_statements

        for statement in postgres_statements():          # includes row level security: safe even if you forgot the migration
            self._exec(statement)

    def _current(self):
        return getattr(self._local, "conn", None)

    def _exec(self, sql, params=()):
        conn = self._current()
        if conn is not None:
            return conn.execute(qmark_to_format(sql), params).rowcount
        with self._pool.connection() as c:               # commits on a clean exit
            return c.execute(qmark_to_format(sql), params).rowcount

    def _all(self, sql, params=()):
        conn = self._current()
        if conn is not None:
            return list(conn.execute(qmark_to_format(sql), params).fetchall())
        with self._pool.connection() as c:
            return list(c.execute(qmark_to_format(sql), params).fetchall())

    @contextmanager
    def tx(self):
        if self._current() is not None:                  # already inside a transaction: join it
            yield
            return
        with self._pool.connection() as conn:            # commit on success, rollback on exception
            self._local.conn = conn
            try:
                yield
            finally:
                self._local.conn = None

    def close(self):
        self._pool.close()
