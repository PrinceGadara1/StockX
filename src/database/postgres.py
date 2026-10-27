"""
src/database/postgres.py

PostgreSQL/TimescaleDB connection pool and session management using SQLAlchemy.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import QueuePool

from config.settings import get_sqlalchemy_url
from src.utils.logger import get_logger

logger = get_logger(__name__)

_engine: Engine | None = None


def get_engine() -> Engine:
    """
    Return the lazily created singleton SQLAlchemy engine configured with QueuePool.
    """
    global _engine
    if _engine is None:
        _engine = create_engine(
            get_sqlalchemy_url(),
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
            # pool_pre_ping tests connection liveness with a lightweight ping prior
            # to checkout, transparently discarding and replacing stale/dead sockets.
            pool_pre_ping=True,
            # pool_recycle recycles connections older than 30 minutes, preventing
            # connection drops caused by server-side or firewall idle timeouts.
            pool_recycle=1800,
        )
        logger.info("Initialized SQLAlchemy engine singleton (pool_size=5, max_overflow=10)")
    return _engine


@contextmanager
def connection_scope() -> Generator[Connection, None, None]:
    """
    Context manager that yields a connection inside a transaction.
    Commits on successful block completion; rolls back on exception.
    """
    engine = get_engine()
    with engine.connect() as conn:
        trans = conn.begin()
        try:
            yield conn
            trans.commit()
        except Exception:
            trans.rollback()
            raise


def check_connection() -> dict[str, Any]:
    """
    Check database connectivity and return server version, TimescaleDB info, and pool status.
    """
    with connection_scope() as conn:
        server_version = conn.execute(text("SELECT version();")).scalar()
        ts_row = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb';")
        ).fetchone()
        timescaledb_installed = ts_row is not None
        timescaledb_version = ts_row[0] if ts_row else None

    pool = get_engine().pool
    status = {
        "server_version": server_version,
        "timescaledb_installed": timescaledb_installed,
        "timescaledb_version": timescaledb_version,
        "pool_status": {
            "pool_size": pool.size(),
            "checked_in": pool.checkedin(),
            "checked_out": pool.checkedout(),
            "overflow": pool.overflow(),
            "summary": pool.status(),
        },
    }
    logger.info(
        "Database connectivity verified (TimescaleDB extension: %s)",
        timescaledb_version if timescaledb_installed else "not installed",
    )
    return status


if __name__ == "__main__":
    import json

    print(json.dumps(check_connection(), indent=2))
