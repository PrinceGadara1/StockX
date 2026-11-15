"""
src/pipeline/load.py

Step 1.4-S5: Airflow-compatible transform & load tasks for the nse_daily_pipeline.

Design rules (from CONTEXT.md):
  - Every public function takes `ds: str` ("YYYY-MM-DD"). Never datetime.now() /
    today() anywhere in this file — the date is always a parameter.
  - Tasks read/write FILE PATHS under data/staging/{ds}/ rather than passing
    DataFrames through XCom.
  - Database writes are idempotent: UPSERT (INSERT ... ON CONFLICT DO UPDATE)
    on primary keys in TimescaleDB, and bulk upserts keyed by unique `url` index
    in MongoDB. Rerunning the same `ds` leaves identical row counts.
  - Redis EOD cache uses settings.REDIS_EOD_TTL (default 18h). The roadmap's
    60s/30s TTLs would expire right after market close and are kept for the
    live DAG.

Usage (pipeline):
    ind_path = compute_indicators_task("2026-11-06")
    counts   = store_task("2026-11-06")
    cached   = update_redis_task("2026-11-06")

Usage (demo):
    python -m src.pipeline.load 2026-11-06
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from config import settings
from src.analytics.indicators import compute_indicators
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Staging directory helper
# ---------------------------------------------------------------------------

_STAGING_ROOT = settings.DATA_DIR / "staging"
_HISTORY_CALENDAR_DAYS = 200  # ~200 calendar days safely covers 120 NSE trading days
_HISTORY_TRADING_DAYS = 120


def _staging_dir(ds: str, *, create: bool = False) -> Path:
    """Return the staging directory for a given `ds`."""
    path = _STAGING_ROOT / ds
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# compute_indicators_task
# ---------------------------------------------------------------------------


def compute_indicators_task(ds: str) -> str:
    """
    Compute technical indicators for `ds` without look-ahead bias:
      1. Read staged data/staging/{ds}/ohlcv.parquet.
      2. Load up to the last 120 trading days of OHLCV history from DataStore
         strictly BEFORE `ds` (no future dates).
      3. Call compute_indicators(..., target_date=ds).
      4. Validate output is non-empty and contains no all-NaN rows.
      5. Write data/staging/{ds}/indicators.parquet and return its path.

    Args:
        ds: Date string in "YYYY-MM-DD" format.

    Returns:
        Path string to data/staging/{ds}/indicators.parquet.
    """
    logger.info("compute_indicators_task: starting for ds=%s", ds)

    staging_dir = _staging_dir(ds)
    ohlcv_path = staging_dir / "ohlcv.parquet"
    if not ohlcv_path.exists():
        raise FileNotFoundError(f"Staged OHLCV file not found: {ohlcv_path}")

    staged_df = pd.read_parquet(ohlcv_path)
    if staged_df is None or staged_df.empty:
        raise ValueError(f"Staged OHLCV file is empty: {ohlcv_path}")

    staged_df = staged_df.copy()
    staged_df["timestamp"] = pd.to_datetime(staged_df["timestamp"], utc=True)
    staged_df["symbol"] = staged_df["symbol"].astype(str).str.strip().str.upper()

    symbols = sorted(staged_df["symbol"].unique().tolist())

    # Cutoff at 00:00 IST on `ds` converted to UTC so both IST-midnight
    # (18:30 UTC previous day) and UTC-midnight bars on `ds` are excluded
    # from historical look-back.
    ist_day_start_utc = pd.Timestamp(ds, tz="Asia/Kolkata").tz_convert("UTC")
    start_dt = (pd.Timestamp(ds, tz="UTC") - pd.Timedelta(days=_HISTORY_CALENDAR_DAYS)).to_pydatetime()
    end_dt = (ist_day_start_utc - pd.Timedelta(microseconds=1)).to_pydatetime()

    with DataStore() as store:
        hist_df = store.get_ohlcv(symbols, start=start_dt, end=end_dt)

    frames: list[pd.DataFrame] = []
    if hist_df is not None and not hist_df.empty:
        hist_df = hist_df.copy()
        hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"], utc=True)
        hist_df["symbol"] = hist_df["symbol"].astype(str).str.strip().str.upper()
        # Defensive guard: strictly dates BEFORE `ds` even if DataStore is mocked.
        hist_df = hist_df[hist_df["timestamp"] < ist_day_start_utc]
        if not hist_df.empty:
            hist_df = (
                hist_df.sort_values(["symbol", "timestamp"])
                .groupby("symbol", group_keys=False)
                .tail(_HISTORY_TRADING_DAYS)
            )
            frames.append(hist_df[["symbol", "timestamp", "close"]])

    frames.append(staged_df[["symbol", "timestamp", "close"]])

    combined_df = pd.concat(frames, ignore_index=True)
    combined_df = (
        combined_df.drop_duplicates(subset=["symbol", "timestamp"], keep="last")
        .sort_values(["symbol", "timestamp"])
        .reset_index(drop=True)
    )

    # NSE daily bars extracted from yfinance arrive at 00:00+05:30 (18:30 UTC of
    # the prior calendar day), whereas compute_indicators compares UTC .dt.date
    # to target_date. Shift to IST wall-clock dates for computation if needed,
    # then restore the exact original UTC timestamps so PKs match `ohlcv`.
    orig_ts_map = dict(zip(staged_df["symbol"], staged_df["timestamp"]))
    staged_ist_dates = staged_df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    staged_utc_dates = staged_df["timestamp"].dt.strftime("%Y-%m-%d")
    shifted_for_ist = bool((staged_ist_dates == ds).all() and (staged_utc_dates != ds).any())

    calc_df = combined_df
    if shifted_for_ist:
        calc_df = combined_df.copy()
        calc_df["timestamp"] = (
            calc_df["timestamp"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
            .dt.tz_localize("UTC")
        )

    indicators_df = compute_indicators(calc_df, target_date=ds)

    if shifted_for_ist and not indicators_df.empty:
        indicators_df["timestamp"] = indicators_df["symbol"].map(orig_ts_map)

    # Validate: non-empty, no all-NaN rows
    if indicators_df is None or indicators_df.empty:
        raise ValueError(f"compute_indicators_task: produced empty indicators for ds={ds}")

    value_cols = [
        c for c in indicators_df.columns if c not in ("symbol", "timestamp", "sma_200")
    ]
    if indicators_df.isna().all(axis=1).any() or (
        value_cols and indicators_df[value_cols].isna().all(axis=1).any()
    ):
        raise ValueError(f"compute_indicators_task: found all-NaN indicator row(s) for ds={ds}")

    out_path = _staging_dir(ds, create=True) / "indicators.parquet"
    indicators_df.to_parquet(out_path, index=False)
    logger.info(
        "compute_indicators_task: wrote %d indicator rows to %s",
        len(indicators_df),
        out_path,
    )
    return str(out_path)


# ---------------------------------------------------------------------------
# store_task
# ---------------------------------------------------------------------------


def store_task(ds: str) -> dict[str, int]:
    """
    Read staged files for `ds` and idempotently store them into TimescaleDB
    (ohlcv, optional fundamentals, technical_indicators) and MongoDB (news).

    Uses INSERT ... ON CONFLICT DO UPDATE on primary keys in TimescaleDB and
    unique `url` index upserts in MongoDB, so rerunning for the same `ds`
    leaves identical row counts.

    Args:
        ds: Date string in "YYYY-MM-DD" format.

    Returns:
        Dictionary of written counts per dataset.
    """
    logger.info("store_task: starting for ds=%s", ds)

    staging_dir = _staging_dir(ds)
    ohlcv_path = staging_dir / "ohlcv.parquet"
    fundamentals_path = staging_dir / "fundamentals.parquet"
    indicators_path = staging_dir / "indicators.parquet"
    news_path = staging_dir / "news.json"

    for required_path in (ohlcv_path, indicators_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required staged file missing: {required_path}")

    ohlcv_df = pd.read_parquet(ohlcv_path)
    indicators_df = pd.read_parquet(indicators_path)

    news_articles: list[dict[str, Any]] | None = None
    if news_path.exists():
        with open(news_path, encoding="utf-8") as fh:
            news_articles = json.load(fh)
    else:
        logger.warning("store_task: %s absent — skipping Mongo news load", news_path)

    fundamentals_df: pd.DataFrame | None = None
    if fundamentals_path.exists():
        fundamentals_df = pd.read_parquet(fundamentals_path)
    else:
        logger.info("store_task: %s absent — skipping fundamentals", fundamentals_path)

    with DataStore() as store:
        ohlcv_count = store.upsert_ohlcv(ohlcv_df)
        fundamentals_count = (
            store.upsert_fundamentals(fundamentals_df)
            if fundamentals_df is not None
            else 0
        )
        indicators_count = store.upsert_indicators(indicators_df)
        news_count = (
            store.insert_news(news_articles) if news_articles is not None else 0
        )

    counts = {
        "ohlcv": ohlcv_count,
        "fundamentals": fundamentals_count,
        "indicators": indicators_count,
        "news": news_count,
    }
    logger.info("store_task: completed for ds=%s -> %s", ds, counts)
    return counts


# ---------------------------------------------------------------------------
# update_redis_task
# ---------------------------------------------------------------------------


def _fetch_nifty50_close(ds: str) -> float | None:
    """
    Fetch the NIFTY 50 index (^NSEI) closing level for `ds` via yfinance.
    Returns None if no bar is available or the request fails.
    """
    try:
        start_str = (pd.Timestamp(ds) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        end_str = (pd.Timestamp(ds) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        df = yf.Ticker("^NSEI").history(start=start_str, end=end_str, interval="1d")
        if df is None or df.empty:
            logger.warning("_fetch_nifty50_close: no data returned for ^NSEI around %s", ds)
            return None

        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            bar_dates = idx.tz_convert("Asia/Kolkata").strftime("%Y-%m-%d")
        else:
            bar_dates = idx.strftime("%Y-%m-%d")

        matching = df[bar_dates == ds]
        if not matching.empty:
            return float(matching["Close"].iloc[-1])

        prior = df[bar_dates <= ds]
        if not prior.empty:
            return float(prior["Close"].iloc[-1])
        return None
    except Exception as exc:
        logger.warning("_fetch_nifty50_close: failed to fetch ^NSEI for %s: %s", ds, exc)
        return None


def update_redis_task(ds: str) -> dict[str, Any]:
    """
    Cache the latest close price per symbol (`price:{SYMBOL}`) and the NIFTY 50
    index value (`index:NIFTY50`) in Redis using `settings.REDIS_EOD_TTL`.

    Args:
        ds: Date string in "YYYY-MM-DD" format.

    Returns:
        Summary dictionary with cached counts, NIFTY 50 value, and TTL used.
    """
    logger.info("update_redis_task: starting for ds=%s", ds)

    ohlcv_path = _staging_dir(ds) / "ohlcv.parquet"
    if not ohlcv_path.exists():
        raise FileNotFoundError(f"Staged OHLCV file not found: {ohlcv_path}")

    ohlcv_df = pd.read_parquet(ohlcv_path)
    if ohlcv_df is None or ohlcv_df.empty:
        raise ValueError(f"Staged OHLCV file is empty: {ohlcv_path}")

    df = ohlcv_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df.dropna(subset=["close"]).sort_values("timestamp")
    latest_closes = df.groupby("symbol")["close"].last()

    # The roadmap's 60s/30s TTLs (PRICE_TTL_SECONDS / INDEX_TTL_SECONDS) would
    # expire right after market close and are kept for the live DAG.
    eod_ttl = settings.REDIS_EOD_TTL
    nifty_close = _fetch_nifty50_close(ds)

    prices_cached = 0
    with DataStore() as store:
        for symbol, close_val in latest_closes.items():
            ok = store.set_price(symbol, float(close_val), ttl=eod_ttl)
            if not ok:
                raise RuntimeError(
                    f"update_redis_task: failed to cache price:{symbol} in Redis (is Redis running?)"
                )
            prices_cached += 1

        if nifty_close is not None:
            idx_ok = store.set_index_value(float(nifty_close), ttl=eod_ttl)
            if not idx_ok:
                raise RuntimeError(
                    "update_redis_task: failed to cache index:NIFTY50 in Redis (is Redis running?)"
                )

    summary = {
        "prices_cached": prices_cached,
        "nifty50_cached": nifty_close,
        "ttl": eod_ttl,
    }
    logger.info("update_redis_task: completed for ds=%s -> %s", ds, summary)
    return summary


# ---------------------------------------------------------------------------
# Demo / CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run compute_indicators, store, and update_redis tasks for a given date."
    )
    parser.add_argument(
        "ds",
        help="Target date in YYYY-MM-DD format (e.g. 2026-11-06)",
    )
    args = parser.parse_args()
    ds_arg: str = args.ds

    print(f"\nRunning load tasks for ds={ds_arg}\n")

    ind_path = compute_indicators_task(ds_arg)
    print(f"[compute_indicators] {ind_path}")

    store_counts = store_task(ds_arg)
    print(f"[store]              {store_counts}")

    redis_summary = update_redis_task(ds_arg)
    print(f"[update_redis]       {redis_summary}\n")

