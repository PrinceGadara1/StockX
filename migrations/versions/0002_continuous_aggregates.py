"""add continuous aggregates: ohlcv_weekly and ohlcv_monthly

Revision ID: 0002_continuous_aggregates
Revises: 0001_core_schema
Create Date: 2026-10-28 22:30:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "0002_continuous_aggregates"
down_revision: Union[str, None] = "0001_core_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Note on WITH NO DATA vs WITH DATA:
    # TimescaleDB continuous aggregates cannot be created WITH DATA inside an active transaction block
    # (PostgreSQL raises "ERROR: CREATE MATERIALIZED VIEW ... WITH DATA cannot run inside a transaction block").
    # Because Alembic executes migrations inside a transactional DDL block (BEGIN ... COMMIT),
    # we create the continuous aggregates WITH NO DATA and register background refresh policies via
    # add_continuous_aggregate_policy(). The background scheduler (or manual CALL refresh_continuous_aggregate()
    # in autocommit/CLI) will materialize and maintain aggregated data once raw OHLCV rows are ingested.

    # 1. Weekly OHLCV Continuous Aggregate
    op.execute(
        """
        CREATE MATERIALIZED VIEW ohlcv_weekly
        WITH (timescaledb.continuous) AS
        SELECT time_bucket('1 week', timestamp) AS bucket,
               symbol,
               first(open, timestamp) AS open,
               max(high) AS high,
               min(low) AS low,
               last(close, timestamp) AS close,
               sum(volume) AS volume
        FROM ohlcv
        GROUP BY bucket, symbol
        WITH NO DATA;
        """
    )

    op.execute(
        """
        SELECT add_continuous_aggregate_policy('ohlcv_weekly',
            start_offset => INTERVAL '1 month',
            end_offset => INTERVAL '1 day',
            schedule_interval => INTERVAL '1 hour',
            if_not_exists => TRUE);
        """
    )

    # 2. Monthly OHLCV Continuous Aggregate
    op.execute(
        """
        CREATE MATERIALIZED VIEW ohlcv_monthly
        WITH (timescaledb.continuous) AS
        SELECT time_bucket('1 month', timestamp) AS bucket,
               symbol,
               first(open, timestamp) AS open,
               max(high) AS high,
               min(low) AS low,
               last(close, timestamp) AS close,
               sum(volume) AS volume
        FROM ohlcv
        GROUP BY bucket, symbol
        WITH NO DATA;
        """
    )

    op.execute(
        """
        SELECT add_continuous_aggregate_policy('ohlcv_monthly',
            start_offset => INTERVAL '6 months',
            end_offset => INTERVAL '1 day',
            schedule_interval => INTERVAL '1 day',
            if_not_exists => TRUE);
        """
    )


def downgrade() -> None:
    op.execute("DROP MATERIALIZED VIEW IF EXISTS ohlcv_monthly CASCADE;")
    op.execute("DROP MATERIALIZED VIEW IF EXISTS ohlcv_weekly CASCADE;")
