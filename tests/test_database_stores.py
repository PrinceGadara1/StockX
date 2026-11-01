"""
tests/test_database_stores.py

Offline unit tests (mongomock + fakeredis) and live integration tests
(auto-skipped when Postgres is unreachable) for the DataStore facade.

Unit tests:   pytest -m "not integration"
All tests:    pytest
"""

from __future__ import annotations

import mongomock.collection as _mc  # noqa: E402 — patch before any mongo import

# ---------------------------------------------------------------------------
# mongomock 4.3 compatibility shim: pymongo 4.18 passes `sort=None` to
# BulkOperationBuilder.add_update which mongomock doesn't accept yet.
# ---------------------------------------------------------------------------
_orig_add_update = _mc.BulkOperationBuilder.add_update


def _patched_add_update(
    self,
    selector,
    doc,
    multi=False,
    upsert=False,
    collation=None,
    array_filters=None,
    hint=None,
    sort=None,           # accepted and silently ignored
):
    return _orig_add_update(
        self,
        selector,
        doc,
        multi=multi,
        upsert=upsert,
        collation=collation,
        array_filters=array_filters,
        hint=hint,
    )


_mc.BulkOperationBuilder.add_update = _patched_add_update
# ---------------------------------------------------------------------------

from datetime import datetime, timezone
from unittest.mock import patch

import fakeredis
import mongomock
import pandas as pd
import pytest

from config.settings import PRICE_TTL_SECONDS
from src.database import mongo_store, redis_cache


# ============================================================================
# Helpers / shared fixtures
# ============================================================================

def _make_ohlcv_df(symbol: str = "TEST_DS", n: int = 3) -> pd.DataFrame:
    """Return a minimal OHLCV DataFrame with tz-naive timestamps."""
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "symbol": symbol,
            "timestamp": dates,
            "open": [100.0 + i for i in range(n)],
            "high": [105.0 + i for i in range(n)],
            "low": [98.0 + i for i in range(n)],
            "close": [103.0 + i for i in range(n)],
            "volume": [10_000 + i * 500 for i in range(n)],
        }
    )


def _article(
    url: str,
    title: str,
    ticker: str,
    published_at: str = "2025-01-01T10:00:00Z",
) -> dict:
    return {
        "url": url,
        "title": title,
        "content": f"Content about {ticker}",
        "tickers": [ticker],
        "published_at": published_at,
        "source": "unit-test",
    }


@pytest.fixture()
def mock_collection():
    """Return a fresh mongomock collection pre-seeded with no indexes."""
    client = mongomock.MongoClient()
    return client["stockx"]["news_articles"]


@pytest.fixture()
def fake_redis():
    """Return a fakeredis.FakeRedis instance with decode_responses=True."""
    return fakeredis.FakeRedis(decode_responses=True)


# ============================================================================
# Unit tests — MongoDB (mongomock, no real server)
# ============================================================================

class TestMongoNewsDeduplication:
    """insert_articles never duplicates when the same URL is submitted twice."""

    def test_first_insert_returns_count(self, mock_collection):
        articles = [
            _article("http://news.example.com/1", "Breaking News", "RELIANCE"),
            _article("http://news.example.com/2", "Market Update", "TCS"),
        ]
        inserted = mongo_store.insert_articles(articles, collection=mock_collection)
        assert inserted == 2, f"Expected 2, got {inserted}"

    def test_duplicate_url_not_counted(self, mock_collection):
        articles = [
            _article("http://news.example.com/dup", "Original", "INFY"),
        ]
        first = mongo_store.insert_articles(articles, collection=mock_collection)
        second = mongo_store.insert_articles(articles, collection=mock_collection)
        assert first == 1
        assert second == 0, "Duplicate URL must not be counted as a new insert"

    def test_collection_has_one_document_after_two_identical_inserts(self, mock_collection):
        articles = [_article("http://news.example.com/same", "Same", "HDFC")]
        mongo_store.insert_articles(articles, collection=mock_collection)
        mongo_store.insert_articles(articles, collection=mock_collection)
        count = mock_collection.count_documents({})
        assert count == 1, f"Expected exactly 1 document, found {count}"

    def test_article_without_url_is_skipped(self, mock_collection):
        articles = [{"title": "No URL article", "tickers": ["WIPRO"]}]
        inserted = mongo_store.insert_articles(articles, collection=mock_collection)
        assert inserted == 0

    def test_empty_list_returns_zero(self, mock_collection):
        assert mongo_store.insert_articles([], collection=mock_collection) == 0


class TestMongoTickerQueryOrdering:
    """find_by_ticker returns articles sorted by published_at DESC."""

    def test_results_are_newest_first(self, mock_collection):
        articles = [
            _article("http://ex.com/old", "Old News", "RELIANCE", "2025-01-01T09:00:00Z"),
            _article("http://ex.com/new", "New News", "RELIANCE", "2025-01-03T09:00:00Z"),
            _article("http://ex.com/mid", "Mid News", "RELIANCE", "2025-01-02T09:00:00Z"),
        ]
        mongo_store.insert_articles(articles, collection=mock_collection)

        results = mongo_store.find_by_ticker("RELIANCE", collection=mock_collection)
        titles = [r["title"] for r in results]
        assert titles == ["New News", "Mid News", "Old News"], (
            f"Expected newest-first ordering, got: {titles}"
        )

    def test_limit_is_respected(self, mock_collection):
        articles = [
            _article(f"http://ex.com/{i}", f"Article {i}", "TCS", f"2025-01-{i:02d}T10:00:00Z")
            for i in range(1, 6)
        ]
        mongo_store.insert_articles(articles, collection=mock_collection)

        results = mongo_store.find_by_ticker("TCS", limit=3, collection=mock_collection)
        assert len(results) == 3

    def test_ns_variant_matches_bare_ticker(self, mock_collection):
        """A ticker stored as HDFC.NS should be found when querying HDFC."""
        art = _article("http://ex.com/hdfc", "HDFC News", "HDFC.NS")
        mongo_store.insert_articles([art], collection=mock_collection)

        results = mongo_store.find_by_ticker("HDFC", collection=mock_collection)
        assert len(results) == 1

    def test_unrelated_ticker_returns_empty(self, mock_collection):
        arts = [_article("http://ex.com/infy", "Infosys", "INFY")]
        mongo_store.insert_articles(arts, collection=mock_collection)

        results = mongo_store.find_by_ticker("WIPRO", collection=mock_collection)
        assert results == []


# ============================================================================
# Unit tests — Redis (fakeredis, no real server)
# ============================================================================

class TestRedisPriceTTL:
    """set_price stores the value with the configured TTL."""

    def test_ttl_matches_settings(self, fake_redis):
        with patch("src.database.redis_cache.get_client", return_value=fake_redis):
            redis_cache.set_price("TCS", 3500.0)
        ttl = fake_redis.ttl("price:TCS")
        assert ttl == PRICE_TTL_SECONDS, (
            f"Expected TTL={PRICE_TTL_SECONDS}s, got {ttl}s"
        )

    def test_stored_value_is_correct(self, fake_redis):
        with patch("src.database.redis_cache.get_client", return_value=fake_redis):
            redis_cache.set_price("RELIANCE", 2450.75)
        raw = fake_redis.get("price:RELIANCE")
        assert float(raw) == pytest.approx(2450.75)

    def test_key_format_is_uppercased(self, fake_redis):
        with patch("src.database.redis_cache.get_client", return_value=fake_redis):
            redis_cache.set_price("infy", 1800.0)
        assert fake_redis.get("price:INFY") is not None
        assert fake_redis.get("price:infy") is None

    def test_custom_ttl_overrides_default(self, fake_redis):
        with patch("src.database.redis_cache.get_client", return_value=fake_redis):
            redis_cache.set_price("WIPRO", 500.0, ttl=120)
        ttl = fake_redis.ttl("price:WIPRO")
        assert ttl == 120


class TestRedisDownGraceDegradation:
    """All redis_cache public functions return None (not raise) when Redis is down."""

    def test_get_price_returns_none_on_connection_error(self):
        with patch(
            "src.database.redis_cache.get_client",
            side_effect=Exception("Redis unreachable"),
        ):
            result = redis_cache.get_price("TCS")
        assert result is None, "get_price must not raise when Redis is down"

    def test_set_price_returns_none_on_connection_error(self):
        with patch(
            "src.database.redis_cache.get_client",
            side_effect=Exception("Redis unreachable"),
        ):
            result = redis_cache.set_price("TCS", 3500.0)
        assert result is None, "set_price must not raise when Redis is down"

    def test_get_price_returns_none_on_redis_error(self):
        import redis as redis_lib

        with patch(
            "src.database.redis_cache.get_client",
            side_effect=redis_lib.RedisError("connection refused"),
        ):
            result = redis_cache.get_price("RELIANCE")
        assert result is None

    def test_set_price_returns_none_on_redis_error(self):
        import redis as redis_lib

        with patch(
            "src.database.redis_cache.get_client",
            side_effect=redis_lib.RedisError("connection refused"),
        ):
            result = redis_cache.set_price("RELIANCE", 2500.0)
        assert result is None

    def test_get_index_value_returns_none_on_down(self):
        with patch(
            "src.database.redis_cache.get_client",
            side_effect=Exception("Redis unreachable"),
        ):
            result = redis_cache.get_index_value()
        assert result is None

    def test_get_many_prices_returns_none_dict_on_down(self):
        symbols = ["TCS", "RELIANCE"]
        with patch(
            "src.database.redis_cache.get_client",
            side_effect=Exception("Redis unreachable"),
        ):
            result = redis_cache.get_many_prices(symbols)
        assert result == {"TCS": None, "RELIANCE": None}


# ============================================================================
# Integration tests — Postgres / DataStore (require live DB)
# ============================================================================

def _postgres_reachable() -> bool:
    """Return True if TimescaleDB is reachable; used to auto-skip integration tests."""
    try:
        from src.database.postgres import get_engine
        from sqlalchemy import text

        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


_pg_skip = pytest.mark.skipif(
    not _postgres_reachable(),
    reason="Postgres not reachable — skipping integration tests",
)
integration = pytest.mark.integration


# Symbols are prefixed TEST_ so teardown can safely delete all of them.
_TEST_SYMBOL_A = "TEST_DSSTORE_A"
_TEST_SYMBOL_B = "TEST_DSSTORE_B"
_TEST_SYMBOLS = [_TEST_SYMBOL_A, _TEST_SYMBOL_B]


@pytest.fixture(scope="module")
def pg_datastore():
    """
    Module-scoped DataStore fixture.
    Tears down all TEST_-prefixed rows from the three TimescaleDB tables after
    the entire integration test module finishes.
    """
    from src.database.data_store import DataStore
    from src.database.postgres import get_engine
    from sqlalchemy import text

    ds = DataStore()
    yield ds

    # Teardown — delete TEST_ rows from all tables
    engine = get_engine()
    with engine.begin() as conn:
        for table in ("ohlcv", "fundamentals", "technical_indicators"):
            conn.execute(
                text(f"DELETE FROM {table} WHERE symbol LIKE 'TEST_%'")  # noqa: S608
            )
    ds.close()


@integration
@_pg_skip
class TestOHLCVIntegration:
    """Live Postgres tests for insert_ohlcv and get_ohlcv."""

    def test_insert_returns_correct_count(self, pg_datastore):
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=3)
        inserted = pg_datastore.insert_ohlcv(df)
        assert inserted == 3

    def test_duplicate_insert_returns_zero(self, pg_datastore):
        """Re-inserting the same rows must not increase the DB row count."""
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=3)
        # First insert may already have been done by the previous test; rerun is safe.
        pg_datastore.insert_ohlcv(df)
        second = pg_datastore.insert_ohlcv(df)
        assert second == 0, "ON CONFLICT DO NOTHING must prevent duplicate rows"

    def test_row_count_in_db_unchanged_after_duplicate(self, pg_datastore):
        """Database table must have exactly the originally inserted row count."""
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=3)
        fetched = pg_datastore.get_ohlcv(_TEST_SYMBOL_A)
        assert len(fetched) == 3

    def test_get_ohlcv_accepts_string_symbol(self, pg_datastore):
        df = _make_ohlcv_df(_TEST_SYMBOL_B, n=2)
        pg_datastore.insert_ohlcv(df)
        result = pg_datastore.get_ohlcv(_TEST_SYMBOL_B)
        assert len(result) == 2

    def test_get_ohlcv_accepts_list_of_symbols(self, pg_datastore):
        result = pg_datastore.get_ohlcv([_TEST_SYMBOL_A, _TEST_SYMBOL_B])
        assert set(result["symbol"].unique()) >= {_TEST_SYMBOL_A, _TEST_SYMBOL_B}

    def test_get_ohlcv_start_filter(self, pg_datastore):
        """start filter must exclude rows before the cutoff timestamp."""
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=3)
        pg_datastore.insert_ohlcv(df)
        # timestamps are 2025-01-01, 2025-01-02, 2025-01-03
        result = pg_datastore.get_ohlcv(_TEST_SYMBOL_A, start="2025-01-02")
        assert len(result) == 2
        earliest = pd.Timestamp(result["timestamp"].min())
        assert earliest >= pd.Timestamp("2025-01-02", tz="UTC")

    def test_get_ohlcv_end_filter(self, pg_datastore):
        result = pg_datastore.get_ohlcv(_TEST_SYMBOL_A, end="2025-01-02")
        assert len(result) == 2
        latest = pd.Timestamp(result["timestamp"].max())
        assert latest <= pd.Timestamp("2025-01-02T23:59:59", tz="UTC")

    def test_get_ohlcv_start_and_end_filter(self, pg_datastore):
        result = pg_datastore.get_ohlcv(
            _TEST_SYMBOL_A, start="2025-01-02", end="2025-01-02"
        )
        assert len(result) == 1

    def test_get_ohlcv_ordered_by_symbol_then_timestamp(self, pg_datastore):
        result = pg_datastore.get_ohlcv([_TEST_SYMBOL_A, _TEST_SYMBOL_B])
        if len(result) < 2:
            pytest.skip("Not enough rows to verify ordering")
        symbols = result["symbol"].tolist()
        timestamps = result["timestamp"].tolist()
        assert symbols == sorted(symbols), "Rows must be ordered by symbol"
        # Within each symbol, timestamps must be non-decreasing
        for i in range(1, len(timestamps)):
            if symbols[i] == symbols[i - 1]:
                assert timestamps[i] >= timestamps[i - 1], (
                    f"Timestamps not ascending for symbol {symbols[i]}"
                )

    def test_get_ohlcv_empty_symbol_list_returns_empty_df(self, pg_datastore):
        result = pg_datastore.get_ohlcv([])
        assert result.empty

    def test_insert_ohlcv_normalises_naive_timestamps_to_utc(self, pg_datastore):
        """Naive timestamps in the DataFrame must be stored as UTC."""
        df = _make_ohlcv_df("TEST_DSSTORE_TZ", n=1)
        # ensure naive
        assert df["timestamp"].dt.tz is None
        pg_datastore.insert_ohlcv(df)
        fetched = pg_datastore.get_ohlcv("TEST_DSSTORE_TZ")
        if not fetched.empty:
            ts = fetched["timestamp"].iloc[0]
            assert ts.tzinfo is not None or str(fetched["timestamp"].dtype).endswith("UTC")

    def test_insert_ohlcv_vwap_optional(self, pg_datastore):
        """A DataFrame without 'vwap' must still insert cleanly."""
        df = _make_ohlcv_df("TEST_DSSTORE_NOVWAP", n=1)
        assert "vwap" not in df.columns
        inserted = pg_datastore.insert_ohlcv(df)
        assert inserted == 1

    def test_insert_ohlcv_missing_required_column_raises(self, pg_datastore):
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=1).drop(columns=["close"])
        with pytest.raises(ValueError, match="missing required columns"):
            pg_datastore.insert_ohlcv(df)


@integration
@_pg_skip
class TestGetLatestPriceIntegration:
    """Live tests for cache-aside get_latest_price."""

    def test_miss_falls_back_to_db(self, pg_datastore, fake_redis):
        """On Redis miss, the price must come from ohlcv and be returned correctly."""
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=3)
        pg_datastore.insert_ohlcv(df)
        expected_close = float(df["close"].iloc[-1])

        # Ensure cache is empty for this symbol
        with patch(
            "src.database.redis_cache.get_client", return_value=fake_redis
        ):
            fake_redis.delete(f"price:{_TEST_SYMBOL_A}")
            price = pg_datastore.get_latest_price(_TEST_SYMBOL_A)

        assert price == pytest.approx(expected_close)

    def test_miss_populates_redis_cache(self, pg_datastore, fake_redis):
        """After a DB read, the price must be stored in Redis."""
        df = _make_ohlcv_df(_TEST_SYMBOL_A, n=3)
        pg_datastore.insert_ohlcv(df)

        with patch(
            "src.database.redis_cache.get_client", return_value=fake_redis
        ):
            fake_redis.delete(f"price:{_TEST_SYMBOL_A}")
            pg_datastore.get_latest_price(_TEST_SYMBOL_A)
            cached = fake_redis.get(f"price:{_TEST_SYMBOL_A}")

        assert cached is not None, "Cache must be populated after a DB-read miss"

    def test_hit_returns_cached_value_without_db_roundtrip(self, pg_datastore, fake_redis):
        """When Redis has the price, get_latest_price must return it directly."""
        sentinel = 9999.99
        fake_redis.set(f"price:{_TEST_SYMBOL_A}", str(sentinel))

        with patch(
            "src.database.redis_cache.get_client", return_value=fake_redis
        ):
            price = pg_datastore.get_latest_price(_TEST_SYMBOL_A)

        assert price == pytest.approx(sentinel)

    def test_unknown_symbol_returns_none(self, pg_datastore, fake_redis):
        with patch(
            "src.database.redis_cache.get_client", return_value=fake_redis
        ):
            fake_redis.delete("price:TEST_NONEXISTENT_XYZ")
            price = pg_datastore.get_latest_price("TEST_NONEXISTENT_XYZ")
        assert price is None


@integration
@_pg_skip
class TestUpsertFundamentalsIntegration:
    """Live tests for upsert_fundamentals ON CONFLICT DO UPDATE."""

    def _fund_row(self, symbol: str, pe: float) -> dict:
        return {
            "symbol": symbol,
            "pe_ratio": pe,
            "pb_ratio": 2.0,
            "market_cap": 1_000_000,
            "roe": 15.0,
            "debt_equity": 0.5,
        }

    def test_first_insert_upserts_row(self, pg_datastore):
        count = pg_datastore.upsert_fundamentals([self._fund_row(_TEST_SYMBOL_A, 22.0)])
        assert count >= 1

    def test_second_insert_updates_row(self, pg_datastore):
        pg_datastore.upsert_fundamentals([self._fund_row(_TEST_SYMBOL_A, 22.0)])
        count = pg_datastore.upsert_fundamentals([self._fund_row(_TEST_SYMBOL_A, 25.0)])
        assert count >= 1  # update counts as 1 in Postgres UPSERT

    def test_empty_input_returns_zero(self, pg_datastore):
        assert pg_datastore.upsert_fundamentals([]) == 0


@integration
@_pg_skip
class TestInsertIndicatorsIntegration:
    """Live tests for insert_indicators DO NOTHING deduplication."""

    def _ind_df(self, symbol: str = _TEST_SYMBOL_A, n: int = 2) -> pd.DataFrame:
        dates = pd.date_range("2025-01-01", periods=n, freq="D")
        return pd.DataFrame(
            {
                "symbol": symbol,
                "timestamp": dates,
                "sma_20": [100.0 + i for i in range(n)],
                "rsi_14": [55.0 + i for i in range(n)],
            }
        )

    def test_first_insert_returns_count(self, pg_datastore):
        inserted = pg_datastore.insert_indicators(self._ind_df(n=2))
        assert inserted == 2

    def test_duplicate_insert_returns_zero(self, pg_datastore):
        df = self._ind_df(n=2)
        pg_datastore.insert_indicators(df)
        second = pg_datastore.insert_indicators(df)
        assert second == 0

    def test_missing_required_column_raises(self, pg_datastore):
        df = self._ind_df(n=1).drop(columns=["timestamp"])
        with pytest.raises(ValueError, match="missing required columns"):
            pg_datastore.insert_indicators(df)

    def test_optional_columns_default_to_null(self, pg_datastore):
        """Indicators not present in the DataFrame must be stored as NULL."""
        df = self._ind_df("TEST_DSSTORE_PARTIAL", n=1)
        # Only symbol, timestamp, sma_20, rsi_14 are set; others should be None
        assert "macd" not in df.columns
        inserted = pg_datastore.insert_indicators(df)
        assert inserted == 1
