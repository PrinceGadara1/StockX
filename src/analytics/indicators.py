"""
src/analytics/indicators.py

Step 1.4-S3: Pipeline-ready technical indicators for the technical_indicators
TimescaleDB hypertable.  All column names match the migration exactly:
    sma_20, sma_50, rsi_14, macd, macd_signal, macd_hist,
    bb_upper, bb_middle, bb_lower
    (sma_200 is intentionally left NULL — needs 200 days of history.)

Design rules (from CONTEXT.md):
  - Pure pandas / numpy — no TA-Lib dependency.
  - Input must be sorted ascending by timestamp before calling any function.
  - No look-ahead bias: every rolling/ewm operation uses only past rows.
  - ~60 trading days of history are required for MA50 and MACD to produce
    valid (non-NaN) values; callers should supply at least that much history.

Usage (pipeline):
    result_df = compute_indicators(ohlcv_df, target_date="2024-11-12")
    data_store.insert_indicators(result_df)

Usage (demo):
    python -m src.analytics.indicators RELIANCE.NS
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from typing import Union

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Individual indicator functions
# Each accepts a pandas Series of close prices sorted ascending by time.
# ---------------------------------------------------------------------------


def sma(close: pd.Series, n: int) -> pd.Series:
    """
    Simple moving average over *n* periods.

    Args:
        close: Close-price series, sorted ascending by timestamp.
        n:     Look-back window in trading days.

    Returns:
        Series of the same length; first n-1 values are NaN.
    """
    return close.rolling(window=n, min_periods=n).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index using Wilder smoothing (EWM, alpha=1/period,
    adjust=False).  This matches the original Wilder definition and
    produces the same values as Bloomberg / TradingView after the warm-up.

    ~60 trading days of history are required for MA50/MACD to be valid;
    RSI itself needs at least *period* rows (14 by default).

    Args:
        close:  Close-price series, sorted ascending by timestamp.
        period: RSI look-back (default 14).

    Returns:
        Series of RSI values in [0, 100]; first *period* values are NaN.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False).mean()

    # Suppress division-by-zero: when avg_loss == 0 RSI is 100 by definition.
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi_series = 100 - (100 / (1 + rs))
    rsi_series[avg_loss == 0] = 100.0

    # Mask the warm-up period so the pipeline doesn't store unreliable values.
    rsi_series.iloc[:period] = float("nan")
    return rsi_series


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal_period: int = 9,
) -> pd.DataFrame:
    """
    MACD indicator (EWM, adjust=False throughout — consistent with Wilder
    convention used by most trading platforms).

    ~60 trading days of history are required for MA50/MACD to be valid;
    MACD itself needs at least *slow* rows (26 by default) for the first
    reliable EMA value, plus *signal_period* more for the signal line.

    Args:
        close:         Close-price series, sorted ascending by timestamp.
        fast:          Fast EMA period (default 12).
        slow:          Slow EMA period (default 26).
        signal_period: Signal line EMA period (default 9).

    Returns:
        DataFrame with columns: macd, macd_signal, macd_hist.
        (Column names match the technical_indicators migration exactly.)
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {"macd": macd_line, "macd_signal": signal_line, "macd_hist": histogram},
        index=close.index,
    )


def bollinger(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """
    Bollinger Bands (simple moving average ± *num_std* standard deviations).

    Args:
        close:   Close-price series, sorted ascending by timestamp.
        window:  Look-back window in trading days (default 20).
        num_std: Number of standard deviations for the bands (default 2).

    Returns:
        DataFrame with columns: bb_upper, bb_middle, bb_lower.
        (Column names match the technical_indicators migration exactly.)
    """
    middle = close.rolling(window=window, min_periods=window).mean()
    std = close.rolling(window=window, min_periods=window).std(ddof=1)

    upper = middle + num_std * std
    lower = middle - num_std * std

    return pd.DataFrame(
        {"bb_upper": upper, "bb_middle": middle, "bb_lower": lower},
        index=close.index,
    )


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------


def compute_indicators(
    ohlcv_df: pd.DataFrame,
    target_date: Union[str, date, datetime],
) -> pd.DataFrame:
    """
    Compute all technical indicators for every symbol in *ohlcv_df* and
    return ONLY the rows for *target_date* shaped for the technical_indicators
    table.

    Strategy (no look-ahead):
        1. For each symbol the FULL history passed in is used to build
           rolling/EWM series.  Pandas rolling/ewm only looks backwards, so
           as long as the caller does not include rows *after* target_date,
           there is zero look-ahead bias.
        2. Only the row whose date matches *target_date* is emitted — keeping
           past indicator values exactly as they were originally computed even
           if the caller calls this function again with more history later.

    Warm-up requirements (documented here and in CONTEXT.md):
        - MA20 / Bollinger (20 d): valid after day 20.
        - MA50:  valid after day 50.
        - MACD (12/26/9): the slow EMA needs ≥26 days; the signal line needs
          ≥9 more — roughly 35+ days before the first non-NaN value.
          In practice **~60 trading days** of history are recommended so that
          the EWM initialisation bias has dissipated and values are reliable.
        - RSI-14: valid after day 14 (Wilder initialisation adds no extra lag
          beyond the first diff, but 60+ days is still recommended).
        - sma_200 is not computed here — it is left NULL per CONTEXT.md
          (200 days of history is out of scope for Step 1.4).

    Args:
        ohlcv_df:    DataFrame with columns [symbol, timestamp, close].
                     Must be sorted ascending by timestamp (per symbol).
                     May contain multiple symbols.
        target_date: The date for which to emit indicator rows.
                     Rows for other dates are discarded from the output.

    Returns:
        DataFrame shaped for direct insertion into technical_indicators:
            symbol, timestamp, sma_20, sma_50, sma_200,
            rsi_14, macd, macd_signal, macd_hist,
            bb_upper, bb_middle, bb_lower
        One row per symbol that has a data point on target_date.
        Returns an empty DataFrame (correct columns) if no symbols match.
    """
    OUTPUT_COLS = [
        "symbol", "timestamp",
        "sma_20", "sma_50", "sma_200",
        "rsi_14",
        "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_middle", "bb_lower",
    ]

    if ohlcv_df is None or ohlcv_df.empty:
        logger.warning("compute_indicators: received empty DataFrame")
        return pd.DataFrame(columns=OUTPUT_COLS)

    # Normalise target_date to a plain date object for comparison.
    if isinstance(target_date, str):
        target_dt = pd.to_datetime(target_date).date()
    elif isinstance(target_date, datetime):
        target_dt = target_date.date()
    else:
        target_dt = target_date  # already a date

    df = ohlcv_df.copy()
    # Ensure timestamp is datetime so we can extract .dt.date
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["_date"] = df["timestamp"].dt.date

    rows: list[dict] = []

    for symbol, grp in df.groupby("symbol", sort=False):
        # Sort ascending — required by all indicator functions.
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        close = grp["close"].astype(float)

        # --- compute full history ---
        s20 = sma(close, 20)
        s50 = sma(close, 50)
        rsi14 = rsi(close, 14)
        macd_df = macd(close, 12, 26, 9)
        bb_df = bollinger(close, 20, 2)

        # --- filter to target_date rows only ---
        mask = grp["_date"] == target_dt
        if not mask.any():
            logger.debug(
                "compute_indicators: symbol %s has no row for %s — skipping",
                symbol,
                target_dt,
            )
            continue

        for idx in grp.index[mask]:
            rows.append(
                {
                    "symbol": symbol,
                    "timestamp": grp.at[idx, "timestamp"],
                    "sma_20": _float_or_none(s20.at[idx]),
                    "sma_50": _float_or_none(s50.at[idx]),
                    "sma_200": None,  # out of scope — needs 200 d history
                    "rsi_14": _float_or_none(rsi14.at[idx]),
                    "macd": _float_or_none(macd_df["macd"].at[idx]),
                    "macd_signal": _float_or_none(macd_df["macd_signal"].at[idx]),
                    "macd_hist": _float_or_none(macd_df["macd_hist"].at[idx]),
                    "bb_upper": _float_or_none(bb_df["bb_upper"].at[idx]),
                    "bb_middle": _float_or_none(bb_df["bb_middle"].at[idx]),
                    "bb_lower": _float_or_none(bb_df["bb_lower"].at[idx]),
                }
            )

    if not rows:
        logger.warning(
            "compute_indicators: no rows produced for target_date=%s", target_dt
        )
        return pd.DataFrame(columns=OUTPUT_COLS)

    result = pd.DataFrame(rows, columns=OUTPUT_COLS)
    logger.info(
        "compute_indicators: produced %d rows for %s", len(result), target_dt
    )
    return result


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _float_or_none(value) -> float | None:
    """Return float if finite, else None (maps to SQL NULL)."""
    try:
        f = float(value)
        return f if pd.notna(f) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Demo / smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute technical indicators for a symbol using stored OHLCV."
    )
    parser.add_argument(
        "symbol",
        help="Symbol exactly as stored in ohlcv (e.g. RELIANCE.NS)",
    )
    args = parser.parse_args()

    from src.database.data_store import DataStore

    symbol = args.symbol.strip().upper()
    end_date = datetime.now(timezone.utc)
    # Load 120 days of history so warm-up periods are covered.
    start_date = pd.Timestamp(end_date) - pd.DateOffset(days=120)

    print(f"\nLoading last 120 days of OHLCV for {symbol} …")
    with DataStore() as ds:
        ohlcv = ds.get_ohlcv(symbol, start=start_date, end=end_date)

    if ohlcv.empty:
        print(f"No OHLCV data found for {symbol}. Run the ingest pipeline first.")
    else:
        print(f"Loaded {len(ohlcv)} rows.  Computing indicators …\n")

        # We want indicators for every date in the data; iterate over dates.
        ohlcv["_date"] = pd.to_datetime(ohlcv["timestamp"], utc=True).dt.date
        all_dates = sorted(ohlcv["_date"].unique())

        all_rows: list[pd.DataFrame] = []
        for d in all_dates:
            subset = ohlcv[ohlcv["_date"] <= d]  # history up to this day only
            row_df = compute_indicators(subset, target_date=d)
            if not row_df.empty:
                all_rows.append(row_df)

        if all_rows:
            full_df = pd.concat(all_rows, ignore_index=True)
            print(full_df.tail(5).to_string(index=False))
        else:
            print("No indicator rows produced.")

