
from .base import IdConflict, SqlStore
from .sqllite import SqliteStore


def open_store(settings) -> SqlStore:
    """Postgres when EVALOPS_DATABASE_URL is set, otherwise a local SQLite file."""
    if settings.uses_postgres:
        from .postgres import PgStore

        return PgStore(settings.database_url, pool_max=settings.pg_pool_max)
    return SqliteStore(settings.sqlite_path)


__all__ = ["SqlStore", "SqliteStore", "IdConflict", "open_store"]