"""
src/data_ingestion/download_nifty50.py

Step 1 of Mini-Project 1.1: download 5 years of daily OHLCV for all 50
NIFTY stocks using yfinance, and store each as its own CSV with a
consistent column schema.

Run directly:
    python -m src.data_ingestion.download_nifty50
"""

import time

import pandas as pd
import yfinance as yf

from config.settings import (
    NIFTY_50_TICKERS,
    RAW_DATA_DIR,
    HISTORY_PERIOD,
    HISTORY_INTERVAL,
    DOWNLOAD_RETRY_ATTEMPTS,
    DOWNLOAD_RETRY_DELAY_SECONDS,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Consistent column schema every downstream script can rely on.
# yfinance's column names/casing have shifted across versions, so we
# normalize explicitly rather than trusting whatever it returns.
STANDARD_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume"]


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize a raw yfinance DataFrame to STANDARD_COLUMNS.

    yfinance sometimes returns a MultiIndex on columns (when auto_adjust
    settings or batch-download mode change), and sometimes omits
    'Adj Close' entirely when auto_adjust=True (because 'Close' is already
    adjusted). We handle both cases explicitly instead of assuming.
    """
    df = df.copy()

    # Flatten MultiIndex columns if present (can happen depending on
    # yfinance version / download mode).
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

    # If auto_adjust already adjusted 'close', there will be no separate
    # 'adj_close' column. In that case, treat close as the adjusted price
    # too, so downstream code can always rely on 'adj_close' existing.
    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]

    missing = set(STANDARD_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema from yfinance, missing columns: {missing}")

    return df[STANDARD_COLUMNS]


def download_single_ticker(ticker: str) -> pd.DataFrame | None:
    """
    Download OHLCV history for one ticker, with retries.

    Returns:
        A standardized DataFrame, or None if all retry attempts failed.
    """
    for attempt in range(1, DOWNLOAD_RETRY_ATTEMPTS + 1):
        try:
            logger.info(f"Downloading {ticker} (attempt {attempt}/{DOWNLOAD_RETRY_ATTEMPTS})")
            raw = yf.Ticker(ticker).history(
                period=HISTORY_PERIOD,
                interval=HISTORY_INTERVAL,
                auto_adjust=False,  # keep both close and adj_close explicitly
            )

            if raw.empty:
                raise ValueError("yfinance returned an empty DataFrame")

            df = _standardize_columns(raw)
            logger.info(f"{ticker}: fetched {len(df)} rows "
                        f"({df['date'].min().date()} to {df['date'].max().date()})")
            return df

        except Exception as exc:
            logger.warning(f"{ticker}: attempt {attempt} failed — {exc}")
            if attempt < DOWNLOAD_RETRY_ATTEMPTS:
                time.sleep(DOWNLOAD_RETRY_DELAY_SECONDS)

    logger.error(f"{ticker}: all {DOWNLOAD_RETRY_ATTEMPTS} attempts failed. Skipping.")
    return None


def download_all(tickers: list[str] | None = None) -> dict[str, int]:
    """
    Download OHLCV for every ticker and write each to its own CSV in
    RAW_DATA_DIR, named '<TICKER_WITHOUT_SUFFIX>.csv'.

    Returns:
        A dict mapping ticker -> rows fetched (0 for tickers that failed),
        useful for a final run summary.
    """
    tickers = tickers or NIFTY_50_TICKERS
    results: dict[str, int] = {}

    logger.info(f"Starting download for {len(tickers)} tickers, period={HISTORY_PERIOD}")
    start_time = time.time()

    for ticker in tickers:
        df = download_single_ticker(ticker)

        if df is None:
            results[ticker] = 0
            continue

        # Strip the .NS suffix for cleaner filenames: RELIANCE.NS -> RELIANCE.csv
        clean_name = ticker.replace(".NS", "")
        out_path = RAW_DATA_DIR / f"{clean_name}.csv"
        df.to_csv(out_path, index=False)
        results[ticker] = len(df)

        # Be polite to Yahoo's endpoint — avoid hammering it back-to-back.
        time.sleep(0.5)

    elapsed = time.time() - start_time
    succeeded = sum(1 for v in results.values() if v > 0)
    failed = len(results) - succeeded

    logger.info(
        f"Download finished in {elapsed:.1f}s | "
        f"succeeded={succeeded} failed={failed} | total rows fetched={sum(results.values())}"
    )

    if failed:
        failed_tickers = [t for t, v in results.items() if v == 0]
        logger.warning(f"Failed tickers: {failed_tickers}")

    return results


if __name__ == "__main__":
    download_all()
