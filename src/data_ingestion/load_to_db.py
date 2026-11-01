"""
src/data_ingestion/load_to_db.py

Bulk-load helpers that push data already on disk into the three backing stores
via the DataStore facade.  Both functions are idempotent: re-running them on
the same files produces identical DB state because the underlying inserts use
ON CONFLICT DO NOTHING (OHLCV) or upsert-on-url (news).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.database.data_store import DataStore
from src.database.mongo_store import ensure_indexes, get_collection
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Column name constants matching the CSV output of stock_fetcher / download_nifty50
# ---------------------------------------------------------------------------
_CSV_DATE_COL = "date"
_CSV_OPEN_COL = "open"
_CSV_HIGH_COL = "high"
_CSV_LOW_COL  = "low"
_CSV_CLOSE_COL = "close"
_CSV_VOLUME_COL = "volume"

_REQUIRED_CSV_COLS = {_CSV_DATE_COL, _CSV_OPEN_COL, _CSV_HIGH_COL, _CSV_LOW_COL,
                      _CSV_CLOSE_COL, _CSV_VOLUME_COL}


def load_ohlcv_from_csv_dir(path: str | Path, ds: DataStore | None = None) -> dict[str, int]:
    """
    Read every ``*.csv`` file in *path*, map columns to the ohlcv table shape,
    and insert via DataStore.insert_ohlcv.

    File-naming convention: ``<SYMBOL>.csv`` (e.g. ``RELIANCE.csv``).
    The symbol is taken from the filename stem, uppercased.

    Column mapping from CSV → ohlcv table:
        date    → timestamp   (tz-aware UTC; source timestamps are IST-aware strings)
        open    → open
        high    → high
        low     → low
        close   → close
        volume  → volume
        vwap    → (high + low + close) / 3
            ^^^ daily-bar proxy: true intraday VWAP needs tick data; this
            three-price average is the standard end-of-day approximation.

    Args:
        path: Directory containing ``*.csv`` files.
        ds:   Optional DataStore to reuse; a new one is created (and closed)
              when not supplied.

    Returns:
        Mapping of symbol → rows inserted (0 means all rows were already present).
    """
    csv_dir = Path(path)
    if not csv_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {csv_dir}")

    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        logger.warning("load_ohlcv_from_csv_dir: no .csv files found in %s", csv_dir)
        return {}

    _own_ds = ds is None
    if _own_ds:
        ds = DataStore()

    results: dict[str, int] = {}

    try:
        for csv_file in csv_files:
            symbol = csv_file.stem.upper()
            try:
                df = pd.read_csv(csv_file)

                missing = _REQUIRED_CSV_COLS - set(df.columns)
                if missing:
                    logger.warning("Skipping %s — missing columns: %s", csv_file.name, sorted(missing))
                    continue

                if df.empty:
                    logger.warning("Skipping %s — file is empty", csv_file.name)
                    results[symbol] = 0
                    continue

                # Map to ohlcv schema
                n_rows = len(df)
                mapped = pd.DataFrame()
                mapped["symbol"] = [symbol] * n_rows
                # parse_datetime handles IST-aware strings like "2021-07-26 00:00:00+05:30"
                mapped["timestamp"] = pd.to_datetime(df[_CSV_DATE_COL], utc=True)
                mapped["open"]      = df[_CSV_OPEN_COL].astype(float).values
                mapped["high"]      = df[_CSV_HIGH_COL].astype(float).values
                mapped["low"]       = df[_CSV_LOW_COL].astype(float).values
                mapped["close"]     = df[_CSV_CLOSE_COL].astype(float).values
                mapped["volume"]    = df[_CSV_VOLUME_COL].astype("Int64").values
                # Daily-bar VWAP proxy: (high + low + close) / 3
                # True intraday VWAP requires per-tick data; this is the
                # standard end-of-day approximation used by most charting platforms.
                mapped["vwap"] = (
                    df[_CSV_HIGH_COL].values + df[_CSV_LOW_COL].values + df[_CSV_CLOSE_COL].values
                ) / 3.0

                total_rows = len(mapped)
                inserted = ds.insert_ohlcv(mapped)
                skipped  = total_rows - inserted

                logger.info(
                    "%-18s  total=%4d  inserted=%4d  skipped=%4d",
                    symbol, total_rows, inserted, skipped,
                )
                results[symbol] = inserted

            except Exception as exc:
                logger.error("Failed to load %s: %s", csv_file.name, exc)
                results[symbol] = 0
    finally:
        if _own_ds:
            ds.close()

    total_inserted = sum(results.values())
    logger.info(
        "load_ohlcv_from_csv_dir: %d symbols processed, %d new rows inserted total",
        len(results),
        total_inserted,
    )
    return results


def load_news_from_snapshot(path: str | Path, ds: DataStore | None = None) -> int:
    """
    Read a snapshot JSON file produced by the news pipeline and push every
    article into MongoDB via DataStore.insert_news.

    Snapshot format::

        {
            "snapshot_date": "<ISO datetime>",
            "stocks": {
                "<SYMBOL>": {
                    "ohlcv": { ... },
                    "news": [
                        {
                            "headline": "...",
                            "summary": "...",
                            "published_ist": "...",
                            "source": "...",
                            "source_url": "...",   ← used as the dedup key
                            "tickers_mentioned": ["SYMBOL", ...]
                        },
                        ...
                    ]
                },
                ...
            }
        }

    Articles are enriched with the ticker symbol before passing to mongo_store
    so that find_by_ticker works correctly.  Re-running is safe: the underlying
    upsert is keyed on ``url``/``source_url``, so no duplicates are created.

    Args:
        path: Path to the ``.json`` snapshot file.
        ds:   Optional DataStore; a new one is created (and closed) if omitted.

    Returns:
        Total number of newly inserted articles across all symbols.
    """
    snap_path = Path(path)
    if not snap_path.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {snap_path}")

    logger.info("load_news_from_snapshot: reading %s", snap_path.name)

    with snap_path.open(encoding="utf-8") as fh:
        snapshot: dict[str, Any] = json.load(fh)

    stocks: dict[str, Any] = snapshot.get("stocks", {})
    if not stocks:
        logger.warning("Snapshot has no 'stocks' section — nothing to load")
        return 0

    # Collect all articles from every symbol in one flat list
    articles: list[dict[str, Any]] = []
    for symbol, data in stocks.items():
        raw_news: list[dict[str, Any]] = data.get("news", [])
        for article in raw_news:
            # Merge tickers_mentioned from the scraper field;
            # the symbol key itself is always authoritative.
            tickers = list(article.get("tickers_mentioned") or [])
            if symbol not in tickers:
                tickers.insert(0, symbol)

            articles.append(
                {
                    "url":          article.get("source_url") or article.get("url"),
                    "headline":     article.get("headline", ""),
                    "title":        article.get("headline", ""),
                    "summary":      article.get("summary", ""),
                    "content":      article.get("summary", ""),
                    "source":       article.get("source", ""),
                    "published_ist": article.get("published_ist"),
                    "published_at": article.get("published_ist"),
                    "tickers":      tickers,
                }
            )

    if not articles:
        logger.info("load_news_from_snapshot: no news articles found in snapshot")
        return 0

    _own_ds = ds is None
    if _own_ds:
        ds = DataStore()

    try:
        inserted = ds.insert_news(articles)
    finally:
        if _own_ds:
            ds.close()

    logger.info(
        "load_news_from_snapshot: %d articles offered, %d newly inserted",
        len(articles),
        inserted,
    )
    return inserted


def init_mongo_indexes() -> None:
    """
    Ensure all required MongoDB indexes exist on the news_articles collection.
    Safe to call on every startup — MongoDB no-ops if indexes already exist.
    """
    col = get_collection()
    created = ensure_indexes(col)
    logger.info("init_mongo_indexes: ensured %d indexes on '%s'", len(created), col.name)
