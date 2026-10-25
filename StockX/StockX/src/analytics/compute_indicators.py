"""
src/analytics/compute_indicators.py

Step 2 of Mini-Project 1.1: load all 50 raw CSVs and compute:
    - 20/50/200-day simple moving averages
    - daily percentage returns
    - 30-day rolling volatility (std dev of returns)
    - correlation matrix across all 50 stocks
    - a single summary CSV with the latest values for every stock
    - [stretch goal] Sharpe ratio per stock, ranked

Run directly:
    python -m src.analytics.compute_indicators
"""

import pandas as pd
import numpy as np

from config.settings import (
    RAW_DATA_DIR,
    SUMMARY_DATA_DIR,
    SMA_WINDOWS,
    ROLLING_VOLATILITY_WINDOW,
    TRADING_DAYS_PER_YEAR,
    RISK_FREE_RATE_ANNUAL,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_all_stocks(raw_dir=None) -> dict[str, pd.DataFrame]:
    """
    Load every CSV in raw_dir into a dict of {ticker: DataFrame}.

    Handles missing data explicitly per the roadmap's "Real-World
    Challenges" section: NaNs from holidays/halts are forward-filled
    (carry the last known price forward) rather than dropped or silently
    ignored — dropping would misalign dates across stocks, and ignoring
    NaNs would silently corrupt every downstream calculation.
    """
    raw_dir = raw_dir or RAW_DATA_DIR
    csv_files = sorted(raw_dir.glob("*.csv"))

    if not csv_files:
        logger.error(f"No CSV files found in {raw_dir}. Run download_nifty50.py first.")
        return {}

    stocks: dict[str, pd.DataFrame] = {}

    for csv_path in csv_files:
        ticker = csv_path.stem
        try:
            df = pd.read_csv(csv_path, parse_dates=["date"])
            df = df.sort_values("date").reset_index(drop=True)

            n_missing = df["adj_close"].isna().sum()
            if n_missing > 0:
                logger.warning(f"{ticker}: {n_missing} missing adj_close values — forward-filling")
                df["adj_close"] = df["adj_close"].ffill()

            stocks[ticker] = df
            logger.info(f"{ticker}: loaded {len(df)} rows")

        except Exception as exc:
            logger.error(f"{ticker}: failed to load — {exc}")

    logger.info(f"Loaded {len(stocks)} stocks total")
    return stocks


def compute_stock_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add SMA columns, daily returns, and rolling volatility to a single
    stock's DataFrame. Uses adjusted close throughout — per the roadmap's
    explicit warning, raw close is distorted by splits/dividends and
    must never be used for return calculations.

    Returns:
        The same DataFrame with new columns added: sma_20, sma_50,
        sma_200, daily_return, rolling_volatility_30d.
    """
    df = df.copy()

    for window in SMA_WINDOWS:
        df[f"sma_{window}"] = df["adj_close"].rolling(window=window).mean()

    # pct_change gives (today - yesterday) / yesterday — the standard
    # definition of daily return.
    df["daily_return"] = df["adj_close"].pct_change()

    df["rolling_volatility_30d"] = (
        df["daily_return"].rolling(window=ROLLING_VOLATILITY_WINDOW).std()
    )

    return df


def compute_sharpe_ratio(daily_returns: pd.Series) -> float:
    """
    Annualized Sharpe ratio from a series of daily returns.

    Sharpe = (annualized mean excess return) / (annualized volatility)

    Daily returns are annualized by scaling with TRADING_DAYS_PER_YEAR
    (252) rather than calendar days, since markets are only open ~252
    days/year — using 365 would understate the annualized figures.
    """
    daily_returns = daily_returns.dropna()
    if daily_returns.empty or daily_returns.std() == 0:
        return np.nan

    daily_risk_free = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR
    excess_returns = daily_returns - daily_risk_free

    annualized_excess_return = excess_returns.mean() * TRADING_DAYS_PER_YEAR
    annualized_volatility = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    return annualized_excess_return / annualized_volatility


def build_correlation_matrix(stocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Build a ticker x ticker correlation matrix from daily returns.

    Aligns all stocks on date first (an inner join via pd.concat with
    outer join then correlation, which naturally handles any
    date-misalignment via pairwise-complete correlation).
    """
    returns_by_ticker = {}
    for ticker, df in stocks.items():
        series = df.set_index("date")["daily_return"]
        returns_by_ticker[ticker] = series

    returns_df = pd.DataFrame(returns_by_ticker)
    corr_matrix = returns_df.corr()
    return corr_matrix


def build_summary(stocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    One row per stock with the *latest* values for every computed metric.
    """
    rows = []
    for ticker, df in stocks.items():
        if df.empty:
            continue
        latest = df.iloc[-1]
        rows.append({
            "ticker": ticker,
            "latest_date": latest["date"],
            "adj_close": latest["adj_close"],
            "sma_20": latest.get("sma_20"),
            "sma_50": latest.get("sma_50"),
            "sma_200": latest.get("sma_200"),
            "daily_return": latest.get("daily_return"),
            "rolling_volatility_30d": latest.get("rolling_volatility_30d"),
        })

    summary_df = pd.DataFrame(rows).sort_values("ticker").reset_index(drop=True)
    return summary_df


def build_sharpe_ranking(stocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Stretch goal: Sharpe ratio per stock (7% annual risk-free rate),
    ranked descending — highest risk-adjusted return first.
    """
    rows = []
    for ticker, df in stocks.items():
        sharpe = compute_sharpe_ratio(df["daily_return"])
        rows.append({"ticker": ticker, "sharpe_ratio": sharpe})

    ranking_df = pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False)
    ranking_df["rank"] = range(1, len(ranking_df) + 1)
    ranking_df = ranking_df[["rank", "ticker", "sharpe_ratio"]].reset_index(drop=True)
    return ranking_df


def run() -> None:
    """Orchestrate the full Step 2 pipeline and write all outputs."""
    logger.info("=== Starting compute_indicators pipeline ===")

    stocks = load_all_stocks()
    if not stocks:
        logger.error("No stock data available. Aborting.")
        return

    logger.info("Computing per-stock metrics (SMA, returns, rolling volatility)...")
    for ticker in stocks:
        stocks[ticker] = compute_stock_metrics(stocks[ticker])

    logger.info("Building summary CSV...")
    summary_df = build_summary(stocks)
    summary_path = SUMMARY_DATA_DIR / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Wrote {summary_path} ({len(summary_df)} rows)")

    logger.info("Building correlation matrix...")
    corr_df = build_correlation_matrix(stocks)
    corr_path = SUMMARY_DATA_DIR / "correlation_matrix.csv"
    corr_df.to_csv(corr_path)
    logger.info(f"Wrote {corr_path} ({corr_df.shape[0]}x{corr_df.shape[1]})")

    logger.info("Building Sharpe ratio ranking (stretch goal)...")
    sharpe_df = build_sharpe_ranking(stocks)
    sharpe_path = SUMMARY_DATA_DIR / "sharpe_ranking.csv"
    sharpe_df.to_csv(sharpe_path, index=False)
    logger.info(f"Wrote {sharpe_path} ({len(sharpe_df)} rows)")

    logger.info("=== Pipeline complete ===")


if __name__ == "__main__":
    run()
