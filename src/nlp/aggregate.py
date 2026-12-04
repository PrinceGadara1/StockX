"""
src/nlp/aggregate.py

Compute recency-weighted daily sentiment per symbol and upsert into TimescaleDB.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
import math
from typing import Any
from zoneinfo import ZoneInfo

from dateutil import parser as dateutil_parser
import pandas as pd
from pymongo.collection import Collection

from config.settings import (
    SENTIMENT_AS_OF_TIME,
    SENTIMENT_HALF_LIFE_HOURS,
    SENTIMENT_LOOKBACK_HOURS,
)
from src.database import mongo_store
from src.database.data_store import DataStore
from src.pipeline.extract import is_trading_day
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
OUTPUT_COLUMNS = ["symbol", "trade_date", "finbert_score", "vader_score", "n_articles"]


def _parse_timestamp(value: Any, default_tz: ZoneInfo | timezone = IST) -> datetime:
    """Parse a datetime, pandas Timestamp, or string into a tz-aware IST datetime."""
    if isinstance(value, pd.Timestamp):
        dt = value.to_pydatetime()
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Timestamp string cannot be empty")
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            dt = dateutil_parser.parse(text)
    else:
        raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=default_tz).astimezone(IST)
    return dt.astimezone(IST)


def _as_of_for_ds(ds: str, as_of_time: str = SENTIMENT_AS_OF_TIME) -> datetime:
    """Return the IST as-of cutoff datetime for trading date `ds` (YYYY-MM-DD)."""
    trade_dt = date.fromisoformat(ds)
    parts = [int(p) for p in as_of_time.strip().split(":")]
    if len(parts) < 2 or len(parts) > 3:
        raise ValueError(f"Invalid SENTIMENT_AS_OF_TIME format: {as_of_time!r}")
    hour, minute = parts[0], parts[1]
    second = parts[2] if len(parts) == 3 else 0
    return datetime(
        trade_dt.year, trade_dt.month, trade_dt.day, hour, minute, second, tzinfo=IST
    )


def _extract_published_ist(doc: dict[str, Any]) -> datetime | None:
    """
    Extract publication time in IST from an article document.
    Prefers `published_ist` (naive treated as Asia/Kolkata); falls back to
    `published_at` (naive treated as UTC, matching mongo_store._map_article).
    """
    raw_ist = doc.get("published_ist")
    if raw_ist is not None and raw_ist != "":
        try:
            return _parse_timestamp(raw_ist, default_tz=IST)
        except Exception as exc:
            logger.warning(
                "Could not parse published_ist=%r for url=%s (%s)",
                raw_ist,
                doc.get("url"),
                exc,
            )
            return None

    raw_utc = doc.get("published_at")
    if raw_utc is not None and raw_utc != "":
        try:
            return _parse_timestamp(raw_utc, default_tz=timezone.utc)
        except Exception as exc:
            logger.warning(
                "Could not parse published_at=%r for url=%s (%s)",
                raw_utc,
                doc.get("url"),
                exc,
            )
            return None

    return None


def _extract_symbols(doc: dict[str, Any]) -> list[str]:
    """Normalize and deduplicate ticker symbols attached to an article document."""
    raw = doc.get("ticker") if doc.get("ticker") is not None else doc.get("tickers")
    if raw is None:
        return []
    if isinstance(raw, str):
        candidates = [raw]
    elif isinstance(raw, (list, tuple, set)):
        candidates = list(raw)
    else:
        return []

    symbols: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        sym = str(item or "").strip().upper()
        if sym.endswith(".NS") or sym.endswith(".BO"):
            sym = sym[:-3]
        if sym and sym not in seen:
            seen.add(sym)
            symbols.append(sym)
    return symbols


def weighted_sentiment(
    items: Sequence[tuple[datetime | str, float | None]],
    as_of: datetime | str,
    half_life_hours: float = SENTIMENT_HALF_LIFE_HOURS,
) -> float | None:
    """
    Compute exponentially recency-weighted mean sentiment at `as_of`.

    Weight = 0.5 ** (age_hours / half_life_hours), ignoring any items strictly
    after `as_of` (no look-ahead). Returns None when no valid items remain.
    """
    if half_life_hours <= 0:
        raise ValueError("half_life_hours must be positive")

    as_of_dt = _parse_timestamp(as_of, default_tz=IST)
    weighted_sum = 0.0
    weight_total = 0.0

    for published_ts, raw_score in items:
        if raw_score is None:
            continue
        score = float(raw_score)
        if math.isnan(score):
            continue

        pub_dt = _parse_timestamp(published_ts, default_tz=IST)
        age_hours = (as_of_dt - pub_dt).total_seconds() / 3600.0
        if age_hours < 0:
            # Strict no look-ahead guard: ignore articles published after as_of.
            continue

        weight = 0.5 ** (age_hours / half_life_hours)
        weighted_sum += weight * score
        weight_total += weight

    if weight_total == 0.0:
        return None
    return weighted_sum / weight_total


def compute_daily_sentiment(
    ds: str,
    *,
    half_life_hours: float = SENTIMENT_HALF_LIFE_HOURS,
    lookback_hours: int = SENTIMENT_LOOKBACK_HOURS,
    as_of_time: str = SENTIMENT_AS_OF_TIME,
    collection: Collection | None = None,
) -> pd.DataFrame:
    """
    Compute recency-weighted FinBERT and VADER sentiment per symbol for date `ds`.

    Only articles in `[as_of - lookback_hours, as_of]` IST are included, and each
    article contributes to every symbol listed in its ticker/tickers array.
    Symbols with no eligible articles are omitted (never fabricated as 0).
    """
    if half_life_hours <= 0:
        raise ValueError("half_life_hours must be positive")
    if lookback_hours <= 0:
        raise ValueError("lookback_hours must be positive")

    as_of = _as_of_for_ds(ds, as_of_time=as_of_time)
    window_start = as_of - timedelta(hours=lookback_hours)
    trade_dt = date.fromisoformat(ds)

    coll = collection if collection is not None else mongo_store.get_collection()
    cursor = coll.find(
        {
            "$or": [
                {"sentiment.vader": {"$exists": True}},
                {"sentiment.finbert": {"$exists": True}},
            ]
        },
        {
            "_id": 0,
            "url": 1,
            "published_ist": 1,
            "published_at": 1,
            "ticker": 1,
            "tickers": 1,
            "sentiment": 1,
        },
    )

    finbert_items: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    vader_items: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
    article_counts: dict[str, int] = defaultdict(int)

    for doc in cursor:
        pub_ist = _extract_published_ist(doc)
        if pub_ist is None or pub_ist < window_start or pub_ist > as_of:
            continue

        symbols = _extract_symbols(doc)
        if not symbols:
            continue

        sentiment = doc.get("sentiment") or {}
        finbert_obj = sentiment.get("finbert")
        vader_obj = sentiment.get("vader")

        fb_score = (
            float(finbert_obj["score"])
            if isinstance(finbert_obj, dict) and finbert_obj.get("score") is not None
            else None
        )
        va_score = (
            float(vader_obj["compound"])
            if isinstance(vader_obj, dict) and vader_obj.get("compound") is not None
            else None
        )
        if fb_score is None and va_score is None:
            continue

        for sym in symbols:
            article_counts[sym] += 1
            if fb_score is not None:
                finbert_items[sym].append((pub_ist, fb_score))
            if va_score is not None:
                vader_items[sym].append((pub_ist, va_score))

    if not article_counts:
        logger.info("compute_daily_sentiment(%s): 0 symbols had eligible articles", ds)
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    rows: list[dict[str, Any]] = []
    for sym in sorted(article_counts):
        fb_weighted = weighted_sentiment(
            finbert_items[sym], as_of=as_of, half_life_hours=half_life_hours
        )
        va_weighted = weighted_sentiment(
            vader_items[sym], as_of=as_of, half_life_hours=half_life_hours
        )
        if fb_weighted is None and va_weighted is None:
            continue
        rows.append(
            {
                "symbol": sym,
                "trade_date": trade_dt,
                "finbert_score": fb_weighted,
                "vader_score": va_weighted,
                "n_articles": article_counts[sym],
            }
        )

    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    logger.info(
        "compute_daily_sentiment(%s): computed %d symbol rows (as_of=%s, lookback=%dh, half_life=%gh)",
        ds,
        len(df),
        as_of.isoformat(),
        lookback_hours,
        half_life_hours,
    )
    return df


def run(
    ds: str,
    *,
    half_life_hours: float = SENTIMENT_HALF_LIFE_HOURS,
    lookback_hours: int = SENTIMENT_LOOKBACK_HOURS,
    collection: Collection | None = None,
    store: DataStore | None = None,
) -> int:
    """
    Compute and idempotently upsert daily sentiment for a single date `ds`.
    Skips non-trading days via `is_trading_day(ds)`.
    """
    if not is_trading_day(ds):
        logger.info("aggregate.run(%s): non-trading day — skipping", ds)
        return 0

    df = compute_daily_sentiment(
        ds,
        half_life_hours=half_life_hours,
        lookback_hours=lookback_hours,
        collection=collection,
    )
    if df.empty:
        logger.info("aggregate.run(%s): no articles in window — 0 rows upserted", ds)
        return 0

    if store is not None:
        return store.upsert_daily_sentiment(df)

    with DataStore() as active_store:
        return active_store.upsert_daily_sentiment(df)


def run_range(
    start: str,
    end: str,
    *,
    half_life_hours: float = SENTIMENT_HALF_LIFE_HOURS,
    lookback_hours: int = SENTIMENT_LOOKBACK_HOURS,
    collection: Collection | None = None,
    store: DataStore | None = None,
) -> dict[str, int]:
    """
    Compute and upsert daily sentiment for every trading day in `[start, end]`.
    """
    start_dt = date.fromisoformat(start)
    end_dt = date.fromisoformat(end)
    if start_dt > end_dt:
        raise ValueError(f"start ({start}) must be <= end ({end})")

    results: dict[str, int] = {}
    if store is not None:
        for ts in pd.date_range(start_dt, end_dt, freq="D"):
            ds = ts.strftime("%Y-%m-%d")
            results[ds] = run(
                ds,
                half_life_hours=half_life_hours,
                lookback_hours=lookback_hours,
                collection=collection,
                store=store,
            )
    else:
        with DataStore() as active_store:
            for ts in pd.date_range(start_dt, end_dt, freq="D"):
                ds = ts.strftime("%Y-%m-%d")
                results[ds] = run(
                    ds,
                    half_life_hours=half_life_hours,
                    lookback_hours=lookback_hours,
                    collection=collection,
                    store=active_store,
                )

    total_rows = sum(results.values())
    logger.info(
        "aggregate.run_range(%s -> %s): processed %d days, upserted %d total rows",
        start,
        end,
        len(results),
        total_rows,
    )
    return results


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for daily sentiment aggregation."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Compute recency-weighted daily sentiment per symbol and upsert into TimescaleDB.",
    )
    parser.add_argument(
        "--ds",
        type=str,
        default=None,
        help="Single date (YYYY-MM-DD) to compute.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Start date (YYYY-MM-DD) for range aggregation.",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="End date (YYYY-MM-DD) for range aggregation.",
    )
    parser.add_argument(
        "--half-life",
        type=float,
        default=SENTIMENT_HALF_LIFE_HOURS,
        help=f"Recency half-life in hours (default: {SENTIMENT_HALF_LIFE_HOURS}).",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=SENTIMENT_LOOKBACK_HOURS,
        help=f"Lookback window in hours (default: {SENTIMENT_LOOKBACK_HOURS}).",
    )
    return parser


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> dict[str, int]:
    """CLI entrypoint for single-date or date-range daily sentiment aggregation."""
    parser = build_parser(prog=prog)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.ds and (args.start or args.end):
        parser.error("Use either --ds or --start/--end, not both.")
    if args.ds:
        count = run(
            args.ds,
            half_life_hours=args.half_life,
            lookback_hours=args.lookback,
        )
        return {args.ds: count}
    if args.start and args.end:
        return run_range(
            args.start,
            args.end,
            half_life_hours=args.half_life,
            lookback_hours=args.lookback,
        )
    parser.error("Provide --ds YYYY-MM-DD or both --start YYYY-MM-DD and --end YYYY-MM-DD.")
    return {}


if __name__ == "__main__":
    summary = main()
    total = sum(summary.values())
    active_days = sum(1 for v in summary.values() if v > 0)
    print(
        f"aggregate complete | days_checked={len(summary)} "
        f"days_with_rows={active_days} rows_upserted={total}"
    )
