"""
src/data_ingestion/stock_fetcher.py

Step 1.2, part 1: a reusable StockDataFetcher class that fetches OHLCV for
*any* single NSE symbol on demand, with proper error handling and retry
logic — as opposed to download_nifty50.py (Step 1.1), which is a one-shot
batch script for exactly the 50 NIFTY tickers.

The roadmap explicitly asks for "Kite Connect or yfinance." This
implementation uses yfinance (no broker account / API approval needed to
get started), but is structured so a KiteConnect-backed fetcher could be
swapped in later without changing any calling code — see the docstring
note on interface consistency below.

Run directly (fetches one example ticker, prints the result):
    python -m src.data_ingestion.stock_fetcher
"""

import time
from typing import Optional

import pandas as pd
import yfinance as yf

from config.settings import DOWNLOAD_RETRY_ATTEMPTS, DOWNLOAD_RETRY_DELAY_SECONDS
from src.utils.logger import get_logger

logger = get_logger(__name__)


class StockDataFetcher:
    """
    Fetches OHLCV data for a single NSE symbol at a time, with retry logic.

    This is intentionally a *class*, not a function, even though right now
    it only wraps yfinance — because Step 1.3+ will likely want a second
    implementation backed by Kite Connect (a real broker API, needed once
    you want near-real-time intraday quotes that yfinance can't reliably
    provide). Keeping the same method signature (`fetch_ohlcv`) across both
    means the rest of your codebase (NewsScraper merging, the database
    layer in Step 1.3) never needs to know or care which backend is
    actually being used underneath — this is the Strategy design pattern.
    """

    def __init__(self, retry_attempts: int = DOWNLOAD_RETRY_ATTEMPTS,
                 retry_delay_seconds: int = DOWNLOAD_RETRY_DELAY_SECONDS):
        self.retry_attempts = retry_attempts
        self.retry_delay_seconds = retry_delay_seconds

    def fetch_ohlcv(self, symbol: str, period: str = "5d",
                     interval: str = "1d") -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV history for one symbol.

        Args:
            symbol: NSE ticker WITHOUT the .NS suffix (e.g. "RELIANCE").
                    The .NS suffix is appended internally, so callers don't
                    need to remember yfinance's symbol convention.
            period: yfinance period string (e.g. "5d", "1mo", "5y").
            interval: yfinance interval string (e.g. "1d", "1h", "5m").

        Returns:
            A standardized DataFrame (date, open, high, low, close,
            adj_close, volume), or None if every retry attempt failed.
        """
        ticker_symbol = f"{symbol.upper()}.NS"

        for attempt in range(1, self.retry_attempts + 1):
            try:
                logger.info(f"Fetching {ticker_symbol} "
                            f"(attempt {attempt}/{self.retry_attempts})")
                raw = yf.Ticker(ticker_symbol).history(
                    period=period, interval=interval, auto_adjust=False
                )

                if raw.empty:
                    raise ValueError(f"No data returned for {ticker_symbol} "
                                      f"— check the symbol is correct and still listed")

                return self._standardize(raw)

            except Exception as exc:
                logger.warning(f"{ticker_symbol}: attempt {attempt} failed — {exc}")
                if attempt < self.retry_attempts:
                    time.sleep(self.retry_delay_seconds)

        logger.error(f"{ticker_symbol}: all {self.retry_attempts} attempts failed.")
        return None

    def fetch_latest_price(self, symbol: str) -> Optional[float]:
        """
        Convenience method: just the most recent closing price for a
        symbol. Built on top of fetch_ohlcv() rather than a separate
        yfinance call — one code path to maintain, not two.
        """
        df = self.fetch_ohlcv(symbol, period="5d", interval="1d")
        if df is None or df.empty:
            return None
        return float(df["adj_close"].iloc[-1])

    @staticmethod
    def _standardize(df: pd.DataFrame) -> pd.DataFrame:
        """Same normalization logic as download_nifty50.py — see that
        file's _standardize_columns() for the detailed reasoning."""
        df = df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df.reset_index()
        df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
        if "adj_close" not in df.columns and "close" in df.columns:
            df["adj_close"] = df["close"]
        return df


if __name__ == "__main__":
    fetcher = StockDataFetcher()
    df = fetcher.fetch_ohlcv("RELIANCE", period="5d")
    if df is not None:
        print(df.tail())
        print(f"\nLatest price: {fetcher.fetch_latest_price('RELIANCE')}")
