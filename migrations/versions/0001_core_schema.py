"""core schema: ohlcv, fundamentals, and technical_indicators

Revision ID: 0001_core_schema
Revises: 
Create Date: 2026-10-28 22:15:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "0001_core_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Ensure TimescaleDB extension is enabled
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")

    # 1. OHLCV table
    op.create_table(
        "ohlcv",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("timestamp", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("open", sa.Numeric(14, 4), nullable=False),
        sa.Column("high", sa.Numeric(14, 4), nullable=False),
        sa.Column("low", sa.Numeric(14, 4), nullable=False),
        sa.Column("close", sa.Numeric(14, 4), nullable=False),
        sa.Column("volume", sa.BigInteger(), nullable=False),
        sa.Column("vwap", sa.Numeric(14, 4), nullable=True),
        sa.PrimaryKeyConstraint("symbol", "timestamp", name="pk_ohlcv"),
    )

    # Why 3 months for daily data:
    # TimescaleDB hypertable chunks should fit comfortably in RAM memory for fast inserts
    # and cache hits. For daily data across ~50 tickers, 3 months (~63 trading days) equates
    # to roughly 3,150 rows (~few hundred KB per chunk). This fits easily into working memory,
    # aligns with quarterly financial / earnings reporting cycles, and avoids the catalog
    # overhead of managing thousands of micro-chunks that smaller intervals (e.g. 1-7 days)
    # would create.
    op.execute(
        "SELECT create_hypertable('ohlcv', 'timestamp', chunk_time_interval => INTERVAL '3 months', if_not_exists => TRUE);"
    )

    # Secondary index on ohlcv for time-series queries (e.g., latest prices)
    op.create_index(
        "ix_ohlcv_timestamp_desc",
        "ohlcv",
        [sa.text("timestamp DESC")],
    )

    # 2. Fundamentals table
    op.create_table(
        "fundamentals",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("pe_ratio", sa.Numeric(14, 4), nullable=True),
        sa.Column("pb_ratio", sa.Numeric(14, 4), nullable=True),
        sa.Column("market_cap", sa.Numeric(18, 4), nullable=True),
        sa.Column("roe", sa.Numeric(14, 4), nullable=True),
        sa.Column("debt_equity", sa.Numeric(14, 4), nullable=True),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("symbol", name="pk_fundamentals"),
    )

    # 3. Technical indicators table (hypertable on timestamp)
    op.create_table(
        "technical_indicators",
        sa.Column("symbol", sa.Text(), nullable=False),
        sa.Column("timestamp", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("sma_20", sa.Numeric(14, 4), nullable=True),
        sa.Column("sma_50", sa.Numeric(14, 4), nullable=True),
        sa.Column("sma_200", sa.Numeric(14, 4), nullable=True),
        sa.Column("rsi_14", sa.Numeric(14, 4), nullable=True),
        sa.Column("macd", sa.Numeric(14, 4), nullable=True),
        sa.Column("macd_signal", sa.Numeric(14, 4), nullable=True),
        sa.Column("macd_hist", sa.Numeric(14, 4), nullable=True),
        sa.Column("bb_upper", sa.Numeric(14, 4), nullable=True),
        sa.Column("bb_middle", sa.Numeric(14, 4), nullable=True),
        sa.Column("bb_lower", sa.Numeric(14, 4), nullable=True),
        sa.PrimaryKeyConstraint("symbol", "timestamp", name="pk_technical_indicators"),
    )

    op.execute(
        "SELECT create_hypertable('technical_indicators', 'timestamp', chunk_time_interval => INTERVAL '3 months', if_not_exists => TRUE);"
    )


def downgrade() -> None:
    op.drop_table("technical_indicators")
    op.drop_table("fundamentals")
    op.drop_index("ix_ohlcv_timestamp_desc", table_name="ohlcv")
    op.drop_table("ohlcv")
    op.execute("DROP EXTENSION IF EXISTS timescaledb CASCADE;")
