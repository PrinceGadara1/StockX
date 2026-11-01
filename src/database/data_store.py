"""
src/database/data_store.py

Unified DataStore facade coordinating TimescaleDB (PostgreSQL),
MongoDB (news articles), and Redis (price cache).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    MetaData,
    Numeric,
    String,
    Table,
    text,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from src.database import mongo_store, postgres, redis_cache
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataStore:
    """
    Unified storage facade over TimescaleDB, MongoDB, and Redis.
    Provides context-manager support and reuses the existing connection pool.
    """

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine or postgres.get_engine()
        self._metadata = MetaData()

        self._ohlcv_table = Table(
            "ohlcv",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("timestamp", DateTime(timezone=True), primary_key=True),
            Column("open", Numeric),
            Column("high", Numeric),
            Column("low", Numeric),
            Column("close", Numeric),
            Column("volume", BigInteger),
            Column("vwap", Numeric),
        )

        self._fundamentals_table = Table(
            "fundamentals",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("pe_ratio", Numeric),
            Column("pb_ratio", Numeric),
            Column("market_cap", Numeric),
            Column("roe", Numeric),
            Column("debt_equity", Numeric),
            Column("updated_at", DateTime(timezone=True)),
        )

        self._indicators_table = Table(
            "technical_indicators",
            self._metadata,
            Column("symbol", String, primary_key=True),
            Column("timestamp", DateTime(timezone=True), primary_key=True),
            Column("sma_20", Numeric),
            Column("sma_50", Numeric),
            Column("sma_200", Numeric),
            Column("rsi_14", Numeric),
            Column("macd", Numeric),
            Column("macd_signal", Numeric),
            Column("macd_hist", Numeric),
            Column("bb_upper", Numeric),
            Column("bb_middle", Numeric),
            Column("bb_lower", Numeric),
        )

    def close(self) -> None:
        """
        Dispose the connection pool and close client sockets.
        """
        if self._engine is not None:
            try:
                self._engine.dispose()
                logger.info("Disposed SQLAlchemy engine connection pool")
            except Exception as exc:
                logger.warning("Error disposing SQLAlchemy engine: %s", exc)

    def __enter__(self) -> DataStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    # -------------------------------------------------------------------------
    # OHLCV Operations (TimescaleDB)
    # -------------------------------------------------------------------------
    def insert_ohlcv(self, df: pd.DataFrame) -> int:
        """
        Insert OHLCV records into TimescaleDB in a single batched statement.
        Uses ON CONFLICT (symbol, timestamp) DO NOTHING to deduplicate.
        Normalises all timestamps to tz-aware UTC.

        Args:
            df: pandas DataFrame containing symbol, timestamp, open, high, low,
                close, volume, and optional vwap columns.

        Returns:
            Number of rows actually inserted into the database.
        """
        if df is None or df.empty:
            return 0

        required_cols = {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], utc=True)
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()

        if "vwap" not in df_clean.columns:
            df_clean["vwap"] = None

        cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "vwap"]
        records = df_clean[cols].to_dict(orient="records")

        # Convert NaN values to None for clean SQL NULL insertion
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None

        # Chunk to stay well under Postgres 65,535 bind parameter limit (8 cols * 5000 = 40,000)
        chunk_size = 5000
        total_inserted = 0

        with self._engine.begin() as conn:
            for i in range(0, len(records), chunk_size):
                chunk = records[i : i + chunk_size]
                stmt = (
                    pg_insert(self._ohlcv_table)
                    .values(chunk)
                    .on_conflict_do_nothing(index_elements=["symbol", "timestamp"])
                )
                res = conn.execute(stmt)
                total_inserted += res.rowcount

        logger.info(
            "insert_ohlcv: inserted %d new rows out of %d attempted",
            total_inserted,
            len(records),
        )
        return total_inserted

    def get_ohlcv(
        self,
        symbols: str | list[str],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV records for one or more symbols from TimescaleDB.
        Constructs strictly parameterized SQL without string interpolation.
        Results are ordered by symbol, timestamp.

        Args:
            symbols: Single ticker string or list of tickers.
            start: Optional start timestamp filter (inclusive).
            end: Optional end timestamp filter (inclusive).

        Returns:
            pandas DataFrame containing matching records.
        """
        if isinstance(symbols, str):
            sym_list = [symbols.strip().upper()]
        elif isinstance(symbols, (list, tuple, set)):
            sym_list = [str(s).strip().upper() for s in symbols if str(s).strip()]
        else:
            sym_list = []

        cols = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "vwap"]
        if not sym_list:
            return pd.DataFrame(columns=cols)

        query_parts = [
            "SELECT symbol, timestamp, open, high, low, close, volume, vwap",
            "FROM ohlcv",
            "WHERE symbol = ANY(:symbols)",
        ]
        params: dict[str, Any] = {"symbols": sym_list}

        if start is not None:
            query_parts.append("AND timestamp >= :start")
            params["start"] = pd.to_datetime(start, utc=True).to_pydatetime()

        if end is not None:
            query_parts.append("AND timestamp <= :end")
            params["end"] = pd.to_datetime(end, utc=True).to_pydatetime()

        query_parts.append("ORDER BY symbol, timestamp")
        stmt = text(" ".join(query_parts))

        with self._engine.connect() as conn:
            df = pd.read_sql(stmt, conn, params=params)

        return df

    # -------------------------------------------------------------------------
    # Price Cache (Cache-Aside via Redis + TimescaleDB)
    # -------------------------------------------------------------------------
    def get_latest_price(self, symbol: str) -> float | None:
        """
        Retrieve latest price using the cache-aside pattern:
        1. Check Redis cache first.
        2. On cache miss, fetch latest close from ohlcv in PostgreSQL.
        3. If found in database, populate Redis and return it.
        4. If not found in database or error, return None.

        Args:
            symbol: Stock symbol.

        Returns:
            Latest price as float, or None if unavailable.
        """
        clean_symbol = symbol.strip().upper()

        # Step 1: Check cache
        cached_price = redis_cache.get_price(clean_symbol)
        if cached_price is not None:
            logger.debug("Cache-aside hit for %s: %s", clean_symbol, cached_price)
            return cached_price

        logger.debug("Cache-aside miss for %s; reading from database", clean_symbol)

        # Step 2: Read latest close from ohlcv
        query = text("""
            SELECT close
            FROM ohlcv
            WHERE symbol = :symbol
            ORDER BY timestamp DESC
            LIMIT 1;
        """)

        with self._engine.connect() as conn:
            val = conn.execute(query, {"symbol": clean_symbol}).scalar()

        if val is not None:
            price = float(val)
            # Step 3: Populate Redis cache
            redis_cache.set_price(clean_symbol, price)
            return price

        return None

    # -------------------------------------------------------------------------
    # News Articles (MongoDB)
    # -------------------------------------------------------------------------
    def insert_news(self, articles: list[dict[str, Any]]) -> int:
        """
        Insert news articles into MongoDB, delegating to mongo_store.

        Args:
            articles: List of article dicts.

        Returns:
            Number of newly inserted/upserted articles.
        """
        return mongo_store.insert_articles(articles)

    def get_news_by_ticker(
        self,
        ticker: str,
        limit: int = 50,
        since: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve news articles mentioning a ticker, sorted by published_at DESC.
        Delegates to mongo_store.

        Args:
            ticker: Stock symbol (e.g. 'RELIANCE').
            limit: Maximum number of articles to return.
            since: Optional cutoff datetime (UTC).

        Returns:
            List of matching article documents.
        """
        return mongo_store.find_by_ticker(ticker=ticker, limit=limit, since=since)

    # -------------------------------------------------------------------------
    # Table Extras (Fundamentals & Technical Indicators)
    # -------------------------------------------------------------------------
    def upsert_fundamentals(self, rows: list[dict[str, Any]] | pd.DataFrame) -> int:
        """
        Upsert fundamental metrics for stock symbols.
        Executes ON CONFLICT (symbol) DO UPDATE with the latest values.

        Args:
            rows: List of dictionaries or DataFrame containing symbol and metrics.

        Returns:
            Number of rows upserted.
        """
        if rows is None:
            return 0

        if isinstance(rows, pd.DataFrame):
            if rows.empty:
                return 0
            df_rows = rows.copy()
            if "updated_at" in df_rows.columns:
                df_rows["updated_at"] = pd.to_datetime(df_rows["updated_at"], utc=True)
            else:
                df_rows["updated_at"] = datetime.now(timezone.utc)
            raw_records = df_rows.to_dict(orient="records")
        elif isinstance(rows, list):
            if not rows:
                return 0
            raw_records = [dict(r) for r in rows]
            for r in raw_records:
                if "updated_at" in r and r["updated_at"] is not None:
                    r["updated_at"] = pd.to_datetime(r["updated_at"], utc=True).to_pydatetime()
                else:
                    r["updated_at"] = datetime.now(timezone.utc)
        else:
            return 0

        cleaned_records: list[dict[str, Any]] = []
        for r in raw_records:
            sym = r.get("symbol")
            if not sym or pd.isna(sym):
                continue
            cleaned_sym = str(sym).strip().upper()
            row_dict = {
                "symbol": cleaned_sym,
                "pe_ratio": r.get("pe_ratio") if not pd.isna(r.get("pe_ratio")) else None,
                "pb_ratio": r.get("pb_ratio") if not pd.isna(r.get("pb_ratio")) else None,
                "market_cap": r.get("market_cap") if not pd.isna(r.get("market_cap")) else None,
                "roe": r.get("roe") if not pd.isna(r.get("roe")) else None,
                "debt_equity": r.get("debt_equity") if not pd.isna(r.get("debt_equity")) else None,
                "updated_at": r.get("updated_at") or datetime.now(timezone.utc),
            }
            cleaned_records.append(row_dict)

        if not cleaned_records:
            return 0

        stmt = pg_insert(self._fundamentals_table).values(cleaned_records)
        update_dict = {
            col: getattr(stmt.excluded, col)
            for col in ["pe_ratio", "pb_ratio", "market_cap", "roe", "debt_equity", "updated_at"]
        }
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol"],
            set_=update_dict,
        )

        with self._engine.begin() as conn:
            res = conn.execute(stmt)
            inserted_count = res.rowcount

        logger.info("upsert_fundamentals: upserted %d rows", inserted_count)
        return inserted_count

    def insert_indicators(self, df: pd.DataFrame) -> int:
        """
        Insert technical indicator series into TimescaleDB.
        Uses ON CONFLICT (symbol, timestamp) DO NOTHING.
        Normalises timestamps to tz-aware UTC.

        Args:
            df: DataFrame containing symbol, timestamp, and indicator values.

        Returns:
            Number of rows actually inserted.
        """
        if df is None or df.empty:
            return 0

        required_cols = {"symbol", "timestamp"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame missing required columns: {sorted(missing_cols)}")

        df_clean = df.copy()
        df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], utc=True)
        df_clean["symbol"] = df_clean["symbol"].astype(str).str.strip().str.upper()

        indicator_cols = [
            "symbol",
            "timestamp",
            "sma_20",
            "sma_50",
            "sma_200",
            "rsi_14",
            "macd",
            "macd_signal",
            "macd_hist",
            "bb_upper",
            "bb_middle",
            "bb_lower",
        ]

        for col in indicator_cols:
            if col not in df_clean.columns:
                df_clean[col] = None

        records = df_clean[indicator_cols].to_dict(orient="records")
        for r in records:
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None

        # Chunk to stay under Postgres bind parameter limit (12 cols * 4000 = 48,000)
        chunk_size = 4000
        total_inserted = 0

        with self._engine.begin() as conn:
            for i in range(0, len(records), chunk_size):
                chunk = records[i : i + chunk_size]
                stmt = (
                    pg_insert(self._indicators_table)
                    .values(chunk)
                    .on_conflict_do_nothing(index_elements=["symbol", "timestamp"])
                )
                res = conn.execute(stmt)
                total_inserted += res.rowcount

        logger.info(
            "insert_indicators: inserted %d new rows out of %d attempted",
            total_inserted,
            len(records),
        )
        return total_inserted

    def check_connection(self) -> dict[str, Any]:
        """
        Verify connectivity status across all three backing stores.
        """
        return {
            "postgres": postgres.check_connection(),
            "mongodb": mongo_store.check_connection(),
            "redis": redis_cache.check_connection(),
        }
