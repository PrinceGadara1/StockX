"""
src/pipeline/extract.py

Step 1.4-S4: Airflow-compatible extract tasks for the nse_daily_pipeline.

Design rules (from CONTEXT.md):
  - Every public function takes `ds: str` ("YYYY-MM-DD"). No datetime.now() /
    today() anywhere in this file — the date is always a parameter, never
    inferred at runtime.
  - Tasks return FILE PATHS (str), never DataFrames.  Airflow serialises
    XCom values through its metadata DB; a full DataFrame would bloat the DB
    and break on large payloads.  File paths are tiny strings.
  - Reruns for the same `ds` overwrite the same staging files (idempotent).
  - Validation runs BEFORE writing.  DataQualityError propagates to the caller
    (Airflow marks the task as FAILED and triggers retries / alerts).

Staging layout:
    data/staging/{ds}/ohlcv.parquet
    data/staging/{ds}/fundamentals.parquet
    data/staging/{ds}/news.json

Usage (pipeline):
    path = fetch_ohlcv_task("2026-11-06")
    path = fetch_fundamentals_task("2026-11-06")
    path = fetch_news_task("2026-11-06")

Usage (demo):
    python -m src.pipeline.extract 2026-11-06
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from config.nse_holidays import NSE_HOLIDAYS
from config.settings import DATA_DIR, NIFTY_50_TICKERS
from src.data_ingestion.fetch_fundamentals import _fetch_one as _fetch_fundamentals_one
from src.data_ingestion.news_scraper import NewsScraper
from src.data_ingestion.stock_fetcher import StockDataFetcher
from src.quality.validators import (
    DataQualityError,
    raise_if_failed,
    run_fundamentals_checks,
    run_news_checks,
    run_ohlcv_checks,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Staging directory helper
# ---------------------------------------------------------------------------

_STAGING_ROOT = DATA_DIR / "staging"


def _staging_dir(ds: str) -> Path:
    """Return (and create) the staging directory for a given `ds`."""
    path = _STAGING_ROOT / ds
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# is_trading_day
# ---------------------------------------------------------------------------


def is_trading_day(ds: str) -> bool:
    """
    Return True when `ds` is a weekday (Mon-Fri) and NOT in NSE_HOLIDAYS.

    NSE_HOLIDAYS is intentionally empty until filled from the official NSE
    calendar — see config/nse_holidays.py.  Weekend detection uses Python's
    date.weekday() where Monday=0, Saturday=5, Sunday=6.

    Args:
        ds: Date string in "YYYY-MM-DD" format.

    Returns:
        True if the exchange is expected to be open on that date.
    """
    dt = pd.Timestamp(ds)
    if dt.weekday() >= 5:          # Saturday=5, Sunday=6
        logger.debug("is_trading_day: %s is a weekend — not a trading day", ds)
        return False
    if ds in NSE_HOLIDAYS:
        logger.debug("is_trading_day: %s is an NSE holiday — not a trading day", ds)
        return False
    return True


# ---------------------------------------------------------------------------
# fetch_ohlcv_task
# ---------------------------------------------------------------------------


def fetch_ohlcv_task(ds: str) -> str:
    """
    Fetch OHLCV bars for all NIFTY 50 symbols for the date `ds`, validate,
    and write to data/staging/{ds}/ohlcv.parquet.

    Strategy:
      - Uses StockDataFetcher.fetch_ohlcv() with period="5d" so we always get
        the most recent trading-day bar even if `ds` falls on a holiday.
      - Keeps only rows whose bar date (IST) matches `ds`.
      - Runs run_ohlcv_checks(); raises DataQualityError on failure.
      - Overwrites the staging file on reruns (idempotent).

    Args:
        ds: Date string "YYYY-MM-DD".

    Returns:
        Absolute path to the written parquet file (str).

    Raises:
        DataQualityError: If validation fails.
        RuntimeError: If no data at all could be fetched.
    """
    logger.info("fetch_ohlcv_task: starting for ds=%s", ds)

    fetcher = StockDataFetcher()
    rows: list[pd.DataFrame] = []
    failed_symbols: list[str] = []

    for ticker_yf in NIFTY_50_TICKERS:
        # StockDataFetcher expects the symbol WITHOUT the .NS suffix
        symbol_bare = ticker_yf.replace(".NS", "").replace(".BO", "").upper()
        df = fetcher.fetch_ohlcv(symbol_bare, period="5d", interval="1d")
        if df is None or df.empty:
            logger.warning("fetch_ohlcv_task: no data for %s", ticker_yf)
            failed_symbols.append(ticker_yf)
            continue

        # Normalise the date column — StockDataFetcher returns "date" or "datetime"
        date_col = "date" if "date" in df.columns else df.columns[0]
        df = df.rename(columns={date_col: "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

        # Keep only the bar matching `ds` (IST date comparison)
        bar_dates = df["timestamp"].dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
        df = df[bar_dates == ds].copy()

        if df.empty:
            logger.debug("fetch_ohlcv_task: %s has no bar for %s", ticker_yf, ds)
            failed_symbols.append(ticker_yf)
            continue

        df["symbol"] = symbol_bare
        rows.append(df)

    if not rows:
        raise RuntimeError(
            f"fetch_ohlcv_task: no OHLCV data fetched for any symbol on {ds}"
        )

    ohlcv_df = pd.concat(rows, ignore_index=True)

    # Ensure required columns exist; add vwap=None if absent
    if "vwap" not in ohlcv_df.columns:
        ohlcv_df["vwap"] = None

    # Validate
    expected_symbols = [
        t.replace(".NS", "").replace(".BO", "").upper() for t in NIFTY_50_TICKERS
    ]
    results = run_ohlcv_checks(ohlcv_df, expected_date=ds, expected_symbols=expected_symbols)
    raise_if_failed(results)

    # Write (overwrites on rerun → idempotent)
    out_path = _staging_dir(ds) / "ohlcv.parquet"
    ohlcv_df.to_parquet(out_path, index=False)
    logger.info(
        "fetch_ohlcv_task: wrote %d rows to %s (%d symbols failed)",
        len(ohlcv_df),
        out_path,
        len(failed_symbols),
    )
    return str(out_path)


# ---------------------------------------------------------------------------
# fetch_fundamentals_task
# ---------------------------------------------------------------------------


def fetch_fundamentals_task(ds: str) -> str:
    """
    Fetch fundamental metrics for all NIFTY 50 symbols, validate, and write
    to data/staging/{ds}/fundamentals.parquet.

    Reuses _fetch_one() from src/data_ingestion/fetch_fundamentals.py.
    Fundamentals are point-in-time snapshots (not bar data), so `ds` is
    attached as `updated_at` for auditability — not used as a filter.

    Args:
        ds: Date string "YYYY-MM-DD".  Stamped onto each row as `updated_at`.

    Returns:
        Absolute path to the written parquet file (str).

    Raises:
        DataQualityError: If validation fails.
        RuntimeError: If no data at all could be fetched.
    """
    logger.info("fetch_fundamentals_task: starting for ds=%s", ds)

    rows = []
    failed: list[str] = []

    for ticker_yf in NIFTY_50_TICKERS:
        row = _fetch_fundamentals_one(ticker_yf)
        if row is None:
            failed.append(ticker_yf)
            continue
        # Stamp ds as updated_at for idempotent reruns
        row["updated_at"] = pd.Timestamp(ds, tz="UTC")
        rows.append(row)

    if not rows:
        raise RuntimeError(
            f"fetch_fundamentals_task: no fundamental data fetched for any symbol on {ds}"
        )

    fund_df = pd.DataFrame(rows)

    # Validate
    expected_symbols = [
        t.replace(".NS", "").replace(".BO", "").upper() for t in NIFTY_50_TICKERS
    ]
    results = run_fundamentals_checks(fund_df, expected_symbols=expected_symbols)
    raise_if_failed(results)

    # Write (overwrites on rerun → idempotent)
    out_path = _staging_dir(ds) / "fundamentals.parquet"
    fund_df.to_parquet(out_path, index=False)
    logger.info(
        "fetch_fundamentals_task: wrote %d rows to %s (%d failed)",
        len(fund_df),
        out_path,
        len(failed),
    )
    return str(out_path)


# ---------------------------------------------------------------------------
# fetch_news_task
# ---------------------------------------------------------------------------


def fetch_news_task(ds: str) -> str:
    """
    Scrape all configured RSS feeds (3+ sources), match tickers, validate,
    and write to data/staging/{ds}/news.json.

    Uses NewsScraper.fetch_all() which already handles retry/backoff,
    deduplication, and IST timestamp normalisation — no logic is duplicated.

    `ds` is stored on each article as `fetch_date` for lineage traceability.
    published_ist datetimes are serialised to ISO 8601 strings so JSON can
    encode them.

    Args:
        ds: Date string "YYYY-MM-DD".

    Returns:
        Absolute path to the written JSON file (str).

    Raises:
        DataQualityError: If validation fails (< 1 article, < 3 sources, etc.)
    """
    logger.info("fetch_news_task: starting for ds=%s", ds)

    scraper = NewsScraper()
    articles = scraper.fetch_all()

    # Stamp fetch_date, normalise field names for the validator, and
    # serialise published_ist (datetime → ISO string).
    # The scraper stores the article link as "source_url"; the validator
    # (and the MongoDB contract in CONTEXT.md) expects "url".
    for art in articles:
        art["fetch_date"] = ds
        # Map source_url → url if url not already present
        if "url" not in art and "source_url" in art:
            art["url"] = art["source_url"]
        pub = art.get("published_ist")
        if pub is not None and hasattr(pub, "isoformat"):
            art["published_ist"] = pub.isoformat()

    # Validate
    results = run_news_checks(articles)
    raise_if_failed(results)

    # Write (overwrites on rerun → idempotent)
    out_path = _staging_dir(ds) / "news.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(articles, fh, ensure_ascii=False, indent=2)

    logger.info(
        "fetch_news_task: wrote %d articles to %s", len(articles), out_path
    )
    return str(out_path)


# ---------------------------------------------------------------------------
# Demo / smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run all three extract tasks for a given date."
    )
    parser.add_argument(
        "ds",
        help='Target date in YYYY-MM-DD format (e.g. 2026-11-06)',
    )
    args = parser.parse_args()
    ds: str = args.ds

    print(f"\nRunning extract tasks for ds={ds}")
    print(f"  is_trading_day({ds}) = {is_trading_day(ds)}\n")

    # --- OHLCV ---
    try:
        ohlcv_path = fetch_ohlcv_task(ds)
        ohlcv_df = pd.read_parquet(ohlcv_path)
        print(f"[ohlcv]        {ohlcv_path}")
        print(f"               {len(ohlcv_df)} rows, {ohlcv_df['symbol'].nunique()} symbols")
    except (DataQualityError, RuntimeError) as exc:
        print(f"[ohlcv]  FAILED: {exc}")

    # --- Fundamentals ---
    try:
        fund_path = fetch_fundamentals_task(ds)
        fund_df = pd.read_parquet(fund_path)
        print(f"\n[fundamentals] {fund_path}")
        print(f"               {len(fund_df)} rows")
    except (DataQualityError, RuntimeError) as exc:
        print(f"\n[fundamentals] FAILED: {exc}")

    # --- News ---
    try:
        news_path = fetch_news_task(ds)
        with open(news_path, encoding="utf-8") as fh:
            articles = json.load(fh)
        print(f"\n[news]         {news_path}")
        print(f"               {len(articles)} articles")
    except DataQualityError as exc:
        print(f"\n[news]         FAILED: {exc}")
