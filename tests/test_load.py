"""
tests/test_load.py

Unit tests for src/pipeline/load.py with a mocked DataStore (no DB/network).
Covers:
  - End-to-end call order across compute_indicators_task -> store_task -> update_redis_task
  - Fundamentals skipped when fundamentals.parquet is absent (Mon-Thu behavior)
  - Redis TTL uses settings.REDIS_EOD_TTL (18h), not the live DAG 60s/30s TTLs
  - No look-ahead bias (history strictly before ds) and validation guards
  - Missing staging files fail loudly (store without extract)
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from config import settings
from src.pipeline import load as load_mod


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_history_df(symbols: list[str], end_before_ds: str = "2026-11-05", days: int = 65) -> pd.DataFrame:
    """Create synthetic ascending OHLCV history ending on `end_before_ds`."""
    dates = pd.bdate_range(end=end_before_ds, periods=days, tz="UTC")
    rows = []
    for sym in symbols:
        for i, ts in enumerate(dates):
            base = 1000.0 + i * 2.5
            rows.append(
                {
                    "symbol": sym,
                    "timestamp": ts,
                    "open": base - 5.0,
                    "high": base + 10.0,
                    "low": base - 10.0,
                    "close": base,
                    "volume": 100000 + i * 100,
                    "vwap": base,
                }
            )
    return pd.DataFrame(rows)


def _stage_extract_files(
    staging_root: Path,
    ds: str,
    *,
    include_fundamentals: bool = True,
    ist_midnight: bool = False,
) -> Path:
    """Write staged ohlcv.parquet, news.json, and optionally fundamentals.parquet."""
    ds_dir = staging_root / ds
    ds_dir.mkdir(parents=True, exist_ok=True)

    if ist_midnight:
        # 00:00 IST on `ds` == 18:30 UTC on the previous day (matches yfinance NSE bars)
        bar_ts = pd.Timestamp(ds, tz="Asia/Kolkata").tz_convert("UTC")
    else:
        bar_ts = pd.Timestamp(ds, tz="UTC")

    ohlcv_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "timestamp": bar_ts,
                "open": 1310.0,
                "high": 1325.0,
                "low": 1305.0,
                "close": 1320.0,
                "volume": 500000,
                "vwap": 1315.0,
            },
            {
                "symbol": "TCS",
                "timestamp": bar_ts,
                "open": 3990.0,
                "high": 4020.0,
                "low": 3980.0,
                "close": 4010.0,
                "volume": 250000,
                "vwap": 4002.0,
            },
        ]
    )
    ohlcv_df.to_parquet(ds_dir / "ohlcv.parquet", index=False)

    if include_fundamentals:
        fund_df = pd.DataFrame(
            [
                {
                    "symbol": "RELIANCE",
                    "pe_ratio": 28.5,
                    "pb_ratio": 2.4,
                    "market_cap": 1800000000000.0,
                    "roe": 0.12,
                    "debt_equity": 0.35,
                    "updated_at": pd.Timestamp(ds, tz="UTC"),
                }
            ]
        )
        fund_df.to_parquet(ds_dir / "fundamentals.parquet", index=False)

    news_articles = [
        {
            "headline": "Reliance posts steady quarter",
            "summary": "Strong retail and telecom performance.",
            "source": "Moneycontrol",
            "url": "https://example.com/news/reliance-q2",
            "published_ist": f"{ds}T10:15:00+05:30",
            "tickers_mentioned": ["RELIANCE"],
        }
    ]
    with open(ds_dir / "news.json", "w", encoding="utf-8") as fh:
        json.dump(news_articles, fh)

    return ds_dir


def _make_mock_store(history_df: pd.DataFrame | None = None) -> MagicMock:
    """Build a context-manager-compatible MagicMock DataStore."""
    store = MagicMock()
    store.__enter__.return_value = store
    store.__exit__.return_value = None
    store.get_ohlcv.return_value = (
        history_df if history_df is not None else pd.DataFrame()
    )
    store.upsert_ohlcv.return_value = 2
    store.upsert_fundamentals.return_value = 1
    store.upsert_indicators.return_value = 2
    store.insert_news.return_value = 1
    store.set_price.return_value = True
    store.set_index_value.return_value = True
    return store


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_call_order_across_load_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Running compute_indicators_task -> store_task -> update_redis_task
    invokes DataStore operations in exact dependency order.
    """
    ds = "2026-11-06"
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    _stage_extract_files(tmp_path, ds, include_fundamentals=True)

    history_df = _make_history_df(["RELIANCE", "TCS"], end_before_ds="2026-11-05", days=65)
    mock_store = _make_mock_store(history_df)

    call_log: list[str] = []
    mock_store.get_ohlcv.side_effect = lambda *a, **kw: (call_log.append("get_ohlcv"), history_df)[1]
    mock_store.upsert_ohlcv.side_effect = lambda *a, **kw: (call_log.append("upsert_ohlcv"), 2)[1]
    mock_store.upsert_fundamentals.side_effect = lambda *a, **kw: (call_log.append("upsert_fundamentals"), 1)[1]
    mock_store.upsert_indicators.side_effect = lambda *a, **kw: (call_log.append("upsert_indicators"), 2)[1]
    mock_store.insert_news.side_effect = lambda *a, **kw: (call_log.append("insert_news"), 1)[1]
    mock_store.set_price.side_effect = lambda *a, **kw: (call_log.append("set_price"), True)[1]
    mock_store.set_index_value.side_effect = lambda *a, **kw: (call_log.append("set_index_value"), True)[1]

    with (
        patch.object(load_mod, "DataStore", return_value=mock_store),
        patch.object(load_mod, "_fetch_nifty50_close", return_value=24510.25),
    ):
        ind_path = load_mod.compute_indicators_task(ds)
        assert Path(ind_path).exists()
        load_mod.store_task(ds)
        load_mod.update_redis_task(ds)

    assert call_log == [
        "get_ohlcv",
        "upsert_ohlcv",
        "upsert_fundamentals",
        "upsert_indicators",
        "insert_news",
        "set_price",
        "set_price",
        "set_index_value",
    ]


def test_store_skips_fundamentals_when_file_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    On Mon-Thu (when fundamentals.parquet does not exist), store_task skips
    upsert_fundamentals and still stores ohlcv, indicators, and news.
    """
    ds = "2026-11-05"
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    ds_dir = _stage_extract_files(tmp_path, ds, include_fundamentals=False)

    # Create a staged indicators.parquet as compute_indicators_task would
    ind_df = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "timestamp": pd.Timestamp(ds, tz="UTC"),
                "sma_20": 1300.0,
                "sma_50": 1280.0,
                "sma_200": None,
                "rsi_14": 55.0,
                "macd": 2.1,
                "macd_signal": 1.8,
                "macd_hist": 0.3,
                "bb_upper": 1330.0,
                "bb_middle": 1300.0,
                "bb_lower": 1270.0,
            }
        ]
    )
    ind_df.to_parquet(ds_dir / "indicators.parquet", index=False)

    mock_store = _make_mock_store()
    with patch.object(load_mod, "DataStore", return_value=mock_store):
        counts = load_mod.store_task(ds)

    mock_store.upsert_ohlcv.assert_called_once()
    mock_store.upsert_fundamentals.assert_not_called()
    mock_store.upsert_indicators.assert_called_once()
    mock_store.insert_news.assert_called_once()
    assert counts["fundamentals"] == 0


def test_update_redis_uses_eod_ttl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    update_redis_task must pass settings.REDIS_EOD_TTL (18h default) to both
    set_price and set_index_value, NOT the live DAG 60s/30s TTLs.
    """
    ds = "2026-11-06"
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    _stage_extract_files(tmp_path, ds, include_fundamentals=False)

    mock_store = _make_mock_store()
    with (
        patch.object(load_mod, "DataStore", return_value=mock_store),
        patch.object(load_mod, "_fetch_nifty50_close", return_value=24538.2),
    ):
        summary = load_mod.update_redis_task(ds)

    assert settings.REDIS_EOD_TTL == 18 * 3600
    assert summary["ttl"] == settings.REDIS_EOD_TTL
    assert summary["prices_cached"] == 2
    assert summary["nifty50_cached"] == 24538.2

    price_calls = mock_store.set_price.call_args_list
    assert len(price_calls) == 2
    for call in price_calls:
        assert call.kwargs["ttl"] == settings.REDIS_EOD_TTL

    mock_store.set_index_value.assert_called_once_with(24538.2, ttl=settings.REDIS_EOD_TTL)


def test_update_redis_raises_when_redis_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Redis is down, set_price returns None and update_redis_task raises."""
    ds = "2026-11-06"
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    _stage_extract_files(tmp_path, ds, include_fundamentals=False)

    mock_store = _make_mock_store()
    mock_store.set_price.return_value = None

    with (
        patch.object(load_mod, "DataStore", return_value=mock_store),
        patch.object(load_mod, "_fetch_nifty50_close", return_value=24538.2),
    ):
        with pytest.raises(RuntimeError, match="Redis"):
            load_mod.update_redis_task(ds)


def test_compute_indicators_handles_ist_midnight_and_no_lookahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    compute_indicators_task works with IST-midnight UTC timestamps (18:30 UTC),
    strips any future/same-day rows from mocked DataStore history, and preserves
    the exact staged UTC timestamps in indicators.parquet.
    """
    ds = "2026-11-06"
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    _stage_extract_files(tmp_path, ds, include_fundamentals=False, ist_midnight=True)

    # Deliberately include a future date (2026-11-09) in mocked history to verify
    # compute_indicators_task filters strictly BEFORE `ds`.
    hist_dates = pd.bdate_range(end="2026-11-05", periods=65, tz="Asia/Kolkata").tz_convert("UTC")
    future_ts = pd.Timestamp("2026-11-09", tz="Asia/Kolkata").tz_convert("UTC")
    rows = []
    for sym in ("RELIANCE", "TCS"):
        for i, ts in enumerate(hist_dates):
            rows.append({"symbol": sym, "timestamp": ts, "close": 1000.0 + i})
        rows.append({"symbol": sym, "timestamp": future_ts, "close": 99999.0})
    hist_df = pd.DataFrame(rows)

    mock_store = _make_mock_store(hist_df)
    with patch.object(load_mod, "DataStore", return_value=mock_store):
        out_path = load_mod.compute_indicators_task(ds)

    ind_df = pd.read_parquet(out_path)
    assert len(ind_df) == 2
    assert set(ind_df["symbol"]) == {"RELIANCE", "TCS"}
    # Original UTC timestamp (18:30 UTC prior day == 00:00 IST on ds) is preserved
    expected_ts = pd.Timestamp(ds, tz="Asia/Kolkata").tz_convert("UTC")
    assert (pd.to_datetime(ind_df["timestamp"], utc=True) == expected_ts).all()
    assert ind_df["sma_50"].notna().all()
    assert ind_df["rsi_14"].notna().all()


def test_compute_indicators_rejects_all_nan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation fails if compute_indicators produces an all-NaN row."""
    ds = "2026-11-06"
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    _stage_extract_files(tmp_path, ds, include_fundamentals=False)

    mock_store = _make_mock_store()
    bad_ind = pd.DataFrame(
        [
            {
                "symbol": "RELIANCE",
                "timestamp": pd.Timestamp(ds, tz="UTC"),
                "sma_20": None,
                "sma_50": None,
                "sma_200": None,
                "rsi_14": None,
                "macd": None,
                "macd_signal": None,
                "macd_hist": None,
                "bb_upper": None,
                "bb_middle": None,
                "bb_lower": None,
            }
        ]
    )
    with (
        patch.object(load_mod, "DataStore", return_value=mock_store),
        patch.object(load_mod, "compute_indicators", return_value=bad_ind),
    ):
        with pytest.raises(ValueError, match="all-NaN"):
            load_mod.compute_indicators_task(ds)


def test_store_without_extract_raises_file_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running store_task without prior extract fails loudly with FileNotFoundError."""
    monkeypatch.setattr(load_mod, "_STAGING_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_mod.store_task("2026-11-06")

