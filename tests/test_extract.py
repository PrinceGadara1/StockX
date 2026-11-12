"""
tests/test_extract.py

Unit tests for src/pipeline/extract.py.

All fetchers are monkeypatched — no network, no database, no filesystem
state required beyond the temp directory pytest provides.

Run:
    pytest tests/test_extract.py -v
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import pytz

from src.quality.validators import DataQualityError

# ---------------------------------------------------------------------------
# Synthetic data factories
# ---------------------------------------------------------------------------

IST = pytz.timezone("Asia/Kolkata")

_DS = "2026-11-06"  # a Friday (trading day)
_SATURDAY = "2026-11-07"
_SUNDAY = "2026-11-08"


def _make_ohlcv_df(ds: str, n_symbols: int = 50) -> pd.DataFrame:
    """Return a minimal valid OHLCV DataFrame with n_symbols rows for ds."""
    ts = pd.Timestamp(ds, tz="UTC")
    symbols = [f"SYM{i:02d}" for i in range(n_symbols)]
    return pd.DataFrame(
        {
            "symbol": symbols,
            "timestamp": ts,
            "open": 100.0,
            "high": 110.0,
            "low": 90.0,
            "close": 105.0,
            "volume": 1_000_000,
            "vwap": None,
        }
    )


def _make_fund_df(n_symbols: int = 50) -> pd.DataFrame:
    symbols = [f"SYM{i:02d}" for i in range(n_symbols)]
    return pd.DataFrame(
        {
            "symbol": symbols,
            "pe_ratio": 15.0,
            "pb_ratio": 2.5,
            "market_cap": 1e12,
            "roe": 0.18,
            "debt_equity": 0.5,
            "updated_at": pd.Timestamp(_DS, tz="UTC"),
        }
    )


def _make_articles(n: int = 10, n_sources: int = 3) -> list[dict]:
    sources = [f"Source{i}" for i in range(n_sources)]
    return [
        {
            "headline": f"Headline {i}",
            "summary": f"Summary {i}",
            "published_ist": datetime(2026, 11, 6, 10, i, 0, tzinfo=IST),
            "source": sources[i % n_sources],
            "source_url": f"https://example.com/article/{i}",
            # "url" is added by fetch_news_task from source_url; include it
            # here so the factory can also be used in direct-validator tests.
            "url": f"https://example.com/article/{i}",
            "tickers_mentioned": [],
            "fetch_date": _DS,
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def patch_staging_root(tmp_path, monkeypatch):
    """Redirect all staging writes to a temp directory so tests are isolated."""
    import src.pipeline.extract as ext

    monkeypatch.setattr(ext, "_STAGING_ROOT", tmp_path / "staging")
    return tmp_path


@pytest.fixture()
def patch_nifty_tickers(monkeypatch):
    """Replace the NIFTY 50 list with a small synthetic list."""
    fake_tickers = [f"SYM{i:02d}.NS" for i in range(50)]
    import src.pipeline.extract as ext

    monkeypatch.setattr(ext, "NIFTY_50_TICKERS", fake_tickers)
    return fake_tickers


# ---------------------------------------------------------------------------
# is_trading_day
# ---------------------------------------------------------------------------


class TestIsTradingDay:
    def test_friday_is_trading_day(self):
        from src.pipeline.extract import is_trading_day

        assert is_trading_day("2026-11-06") is True  # Friday

    def test_saturday_is_not_trading_day(self):
        from src.pipeline.extract import is_trading_day

        assert is_trading_day(_SATURDAY) is False

    def test_sunday_is_not_trading_day(self):
        from src.pipeline.extract import is_trading_day

        assert is_trading_day(_SUNDAY) is False

    def test_monday_is_trading_day(self):
        from src.pipeline.extract import is_trading_day

        assert is_trading_day("2026-11-09") is True  # Monday

    def test_holiday_is_not_trading_day(self, monkeypatch):
        """A date injected into NSE_HOLIDAYS must return False."""
        import config.nse_holidays as nh
        import src.pipeline.extract as ext

        fake_holidays = frozenset({"2026-11-06"})
        monkeypatch.setattr(nh, "NSE_HOLIDAYS", fake_holidays)
        monkeypatch.setattr(ext, "NSE_HOLIDAYS", fake_holidays)
        from src.pipeline.extract import is_trading_day

        assert is_trading_day("2026-11-06") is False


# ---------------------------------------------------------------------------
# fetch_ohlcv_task
# ---------------------------------------------------------------------------


class TestFetchOhlcvTask:
    def _mock_fetcher(self, monkeypatch, df_per_call):
        """
        Patch StockDataFetcher.fetch_ohlcv to return df_per_call for every
        symbol.  df_per_call may be a DataFrame or None.
        """
        import src.pipeline.extract as ext

        class _FakeFetcher:
            def fetch_ohlcv(self, symbol, period="5d", interval="1d"):
                return df_per_call

        monkeypatch.setattr(ext, "StockDataFetcher", _FakeFetcher)

    def _make_fetcher_df(self, ds: str) -> pd.DataFrame:
        """DataFrame that StockDataFetcher.fetch_ohlcv would return (has 'date' col)."""
        ts = pd.Timestamp(ds).tz_localize("UTC")
        return pd.DataFrame(
            {
                "date": [ts],
                "open": [100.0],
                "high": [110.0],
                "low": [90.0],
                "close": [105.0],
                "adj_close": [105.0],
                "volume": [1_000_000],
            }
        )

    def test_happy_path_writes_parquet(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetcher(monkeypatch, self._make_fetcher_df(_DS))
        from src.pipeline.extract import fetch_ohlcv_task

        path = fetch_ohlcv_task(_DS)
        assert Path(path).exists(), "staging parquet should exist"
        df = pd.read_parquet(path)
        assert len(df) == 50
        assert "symbol" in df.columns
        assert "close" in df.columns

    def test_happy_path_returns_string_path(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetcher(monkeypatch, self._make_fetcher_df(_DS))
        from src.pipeline.extract import fetch_ohlcv_task

        path = fetch_ohlcv_task(_DS)
        assert isinstance(path, str)
        assert path.endswith("ohlcv.parquet")

    def test_rerun_overwrites_file(self, monkeypatch, patch_nifty_tickers):
        """Running twice for the same ds must produce the same result, not duplicate rows."""
        self._mock_fetcher(monkeypatch, self._make_fetcher_df(_DS))
        from src.pipeline.extract import fetch_ohlcv_task

        path1 = fetch_ohlcv_task(_DS)
        path2 = fetch_ohlcv_task(_DS)
        assert path1 == path2  # same path
        df = pd.read_parquet(path2)
        assert len(df) == 50  # exactly 50, not 100

    def test_bad_data_raises_data_quality_error(self, monkeypatch, patch_nifty_tickers):
        """NaN in close should trigger DataQualityError."""
        bad_df = self._make_fetcher_df(_DS).copy()
        bad_df["close"] = float("nan")
        self._mock_fetcher(monkeypatch, bad_df)
        from src.pipeline.extract import fetch_ohlcv_task

        with pytest.raises(DataQualityError):
            fetch_ohlcv_task(_DS)

    def test_no_data_at_all_raises_runtime_error(self, monkeypatch, patch_nifty_tickers):
        """When every symbol returns None, raise RuntimeError (no DataQualityError)."""
        self._mock_fetcher(monkeypatch, None)
        from src.pipeline.extract import fetch_ohlcv_task

        with pytest.raises(RuntimeError, match="no OHLCV data fetched"):
            fetch_ohlcv_task(_DS)

    def test_staging_path_contains_ds(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetcher(monkeypatch, self._make_fetcher_df(_DS))
        from src.pipeline.extract import fetch_ohlcv_task

        path = fetch_ohlcv_task(_DS)
        assert _DS in path


# ---------------------------------------------------------------------------
# fetch_fundamentals_task
# ---------------------------------------------------------------------------


class TestFetchFundamentalsTask:
    def _mock_fetch_one(self, monkeypatch, row_or_none):
        import src.pipeline.extract as ext

        def _fake_fetch_one(ticker_yf):
            if row_or_none is None:
                return None
            symbol = ticker_yf.replace(".NS", "").upper()
            return {**row_or_none, "symbol": symbol}

        monkeypatch.setattr(ext, "_fetch_fundamentals_one", _fake_fetch_one)

    def _good_row(self):
        return {
            "symbol": "PLACEHOLDER",
            "pe_ratio": 15.0,
            "pb_ratio": 2.5,
            "market_cap": 1e12,
            "roe": 0.18,
            "debt_equity": 0.5,
            "updated_at": pd.Timestamp(_DS, tz="UTC"),
        }

    def test_happy_path_writes_parquet(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetch_one(monkeypatch, self._good_row())
        from src.pipeline.extract import fetch_fundamentals_task

        path = fetch_fundamentals_task(_DS)
        assert Path(path).exists()
        df = pd.read_parquet(path)
        assert len(df) == 50

    def test_happy_path_returns_string_path(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetch_one(monkeypatch, self._good_row())
        from src.pipeline.extract import fetch_fundamentals_task

        path = fetch_fundamentals_task(_DS)
        assert isinstance(path, str)
        assert path.endswith("fundamentals.parquet")

    def test_rerun_overwrites_file(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetch_one(monkeypatch, self._good_row())
        from src.pipeline.extract import fetch_fundamentals_task

        path1 = fetch_fundamentals_task(_DS)
        path2 = fetch_fundamentals_task(_DS)
        assert path1 == path2
        df = pd.read_parquet(path2)
        assert len(df) == 50  # not doubled

    def test_bad_market_cap_raises(self, monkeypatch, patch_nifty_tickers):
        bad_row = {**self._good_row(), "market_cap": -1.0}
        self._mock_fetch_one(monkeypatch, bad_row)
        from src.pipeline.extract import fetch_fundamentals_task

        with pytest.raises(DataQualityError):
            fetch_fundamentals_task(_DS)

    def test_no_data_raises_runtime_error(self, monkeypatch, patch_nifty_tickers):
        self._mock_fetch_one(monkeypatch, None)
        from src.pipeline.extract import fetch_fundamentals_task

        with pytest.raises(RuntimeError, match="no fundamental data"):
            fetch_fundamentals_task(_DS)


# ---------------------------------------------------------------------------
# fetch_news_task
# ---------------------------------------------------------------------------


class TestFetchNewsTask:
    def _mock_scraper(self, monkeypatch, articles):
        import src.pipeline.extract as ext

        class _FakeScraper:
            def fetch_all(self):
                return articles

        monkeypatch.setattr(ext, "NewsScraper", _FakeScraper)

    def test_happy_path_writes_json(self, monkeypatch):
        self._mock_scraper(monkeypatch, _make_articles(10, 3))
        from src.pipeline.extract import fetch_news_task

        path = fetch_news_task(_DS)
        assert Path(path).exists()
        with open(path) as fh:
            data = json.load(fh)
        assert len(data) == 10

    def test_happy_path_returns_string_path(self, monkeypatch):
        self._mock_scraper(monkeypatch, _make_articles(10, 3))
        from src.pipeline.extract import fetch_news_task

        path = fetch_news_task(_DS)
        assert isinstance(path, str)
        assert path.endswith("news.json")

    def test_rerun_overwrites_file(self, monkeypatch):
        self._mock_scraper(monkeypatch, _make_articles(10, 3))
        from src.pipeline.extract import fetch_news_task

        path1 = fetch_news_task(_DS)
        path2 = fetch_news_task(_DS)
        assert path1 == path2
        with open(path2) as fh:
            data = json.load(fh)
        assert len(data) == 10  # not doubled

    def test_too_few_sources_raises(self, monkeypatch):
        """Only 2 distinct sources should trigger DataQualityError (threshold: >= 3)."""
        self._mock_scraper(monkeypatch, _make_articles(10, n_sources=2))
        from src.pipeline.extract import fetch_news_task

        with pytest.raises(DataQualityError):
            fetch_news_task(_DS)

    def test_empty_articles_raises(self, monkeypatch):
        self._mock_scraper(monkeypatch, [])
        from src.pipeline.extract import fetch_news_task

        with pytest.raises(DataQualityError):
            fetch_news_task(_DS)

    def test_fetch_date_stamped_on_articles(self, monkeypatch):
        self._mock_scraper(monkeypatch, _make_articles(5, 3))
        from src.pipeline.extract import fetch_news_task

        path = fetch_news_task(_DS)
        with open(path) as fh:
            data = json.load(fh)
        assert all(a.get("fetch_date") == _DS for a in data)
