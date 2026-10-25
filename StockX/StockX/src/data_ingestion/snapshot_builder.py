"""
src/data_ingestion/snapshot_builder.py

Step 1.2, part 3: merge StockDataFetcher's OHLCV output and NewsScraper's
article output into one unified daily snapshot — for each stock, that
day's OHLCV plus all news articles that mention it — and save as JSON.

Run directly:
    python -m src.data_ingestion.snapshot_builder
"""

import json
from datetime import datetime, date
from pathlib import Path

from config.settings import NIFTY_50_TICKERS, SNAPSHOT_DIR
from src.data_ingestion.stock_fetcher import StockDataFetcher
from src.data_ingestion.news_scraper import NewsScraper
from src.utils.logger import get_logger

logger = get_logger(__name__)


class _DateTimeEncoder(json.JSONEncoder):
    """
    json.dumps() doesn't know how to serialize datetime/date objects by
    default — it raises TypeError. This tells it: "when you hit a
    datetime or date, convert it to an ISO 8601 string first." Passed to
    json.dump() via the `cls=` parameter.
    """
    def default(self, obj):
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        return super().default(obj)


def build_daily_snapshot(tickers: list[str] = None) -> dict:
    """
    For each ticker, fetch its latest OHLCV bar and attach every news
    article (from a single combined news fetch) that mentions it.

    Returns:
        A dict: {
            "snapshot_date": "...",
            "stocks": {
                "RELIANCE": {"ohlcv": {...}, "news": [...]},
                ...
            }
        }
    """
    tickers = tickers or NIFTY_50_TICKERS
    clean_symbols = [t.replace(".NS", "") for t in tickers]

    logger.info("=== Building daily snapshot ===")

    # Fetch news ONCE for all stocks, not once per stock — RSS feeds
    # aren't ticker-specific, so re-fetching per ticker would be 50x
    # wasted network calls for identical data.
    logger.info("Fetching news (single pass for all tickers)...")
    scraper = NewsScraper()
    all_articles = scraper.fetch_all()

    fetcher = StockDataFetcher()
    snapshot = {
        "snapshot_date": datetime.now().isoformat(),
        "stocks": {},
    }

    for symbol in clean_symbols:
        logger.info(f"Building snapshot for {symbol}...")

        ohlcv_df = fetcher.fetch_ohlcv(symbol, period="5d", interval="1d")
        latest_ohlcv = None
        if ohlcv_df is not None and not ohlcv_df.empty:
            latest_row = ohlcv_df.iloc[-1]
            latest_ohlcv = {
                "date": latest_row["date"].isoformat(),
                "open": float(latest_row["open"]),
                "high": float(latest_row["high"]),
                "low": float(latest_row["low"]),
                "close": float(latest_row["close"]),
                "adj_close": float(latest_row["adj_close"]),
                "volume": int(latest_row["volume"]),
            }

        # An article belongs to this stock if its ticker-mention list
        # includes this symbol — one article can legitimately belong to
        # multiple stocks (e.g. "Reliance and Tata Motors both rallied").
        related_news = [
            article for article in all_articles
            if symbol in article["tickers_mentioned"]
        ]

        snapshot["stocks"][symbol] = {
            "ohlcv": latest_ohlcv,
            "news": related_news,
        }

    return snapshot


def save_snapshot(snapshot: dict, output_dir: Path = None) -> Path:
    """Save the snapshot dict as a dated JSON file."""
    output_dir = output_dir or SNAPSHOT_DIR
    filename = f"snapshot_{datetime.now():%Y%m%d}.json"
    out_path = output_dir / filename

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, cls=_DateTimeEncoder, indent=2, ensure_ascii=False)

    logger.info(f"Saved snapshot to {out_path}")
    return out_path


if __name__ == "__main__":
    snapshot = build_daily_snapshot()
    save_snapshot(snapshot)
