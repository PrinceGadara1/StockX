"""
src/nlp/plots.py

Plot closing price vs daily FinBERT sentiment and compute descriptive return correlations.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

from config.settings import PROJECT_ROOT
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MIN_CORR_SAMPLES = 10


def _normalize_symbol(symbol: str) -> tuple[str, str]:
    """Return (display_symbol, bare_symbol) in uppercase."""
    clean = symbol.strip().upper()
    if not clean:
        raise ValueError("symbol must be a non-empty string")
    bare = clean[:-3] if clean.endswith((".NS", ".BO")) else clean
    return clean, bare


def _pair_correlation(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
) -> dict[str, Any]:
    """
    Compute Pearson and Spearman correlations on non-null pairs of (x_col, y_col).
    """
    # Correlation here is purely descriptive on historical observations, NOT predictive.
    valid = df[[x_col, y_col]].dropna()
    n = int(len(valid))
    too_few = n < MIN_CORR_SAMPLES

    if n < 2 or valid[x_col].nunique() < 2 or valid[y_col].nunique() < 2:
        return {
            "n": n,
            "too_few": too_few,
            "pearson": None,
            "pearson_p": None,
            "spearman": None,
            "spearman_p": None,
        }

    x_vals = valid[x_col].astype(float).to_numpy()
    y_vals = valid[y_col].astype(float).to_numpy()
    pr, pp = stats.pearsonr(x_vals, y_vals)
    sr, sp = stats.spearmanr(x_vals, y_vals)
    return {
        "n": n,
        "too_few": too_few,
        "pearson": float(pr),
        "pearson_p": float(pp),
        "spearman": float(sr),
        "spearman_p": float(sp),
    }


def compute_sentiment_correlations(aligned_df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute same-day and next-day close returns and their Pearson/Spearman
    correlations with `finbert_score`.

    Expects `aligned_df` sorted ascending by `trade_date` with `close` and
    `finbert_score` columns (NaN on no-news days).
    """
    # Correlation here is descriptive (exploratory summary), NOT predictive.
    if aligned_df is None or aligned_df.empty:
        empty_pair = {
            "n": 0,
            "too_few": True,
            "pearson": None,
            "pearson_p": None,
            "spearman": None,
            "spearman_p": None,
        }
        logger.warning("Too few points to conclude (n=0 < %d)", MIN_CORR_SAMPLES)
        return {"same_day": dict(empty_pair), "next_day": dict(empty_pair), "too_few": True}

    work = aligned_df.sort_values("trade_date").copy()
    work["close"] = work["close"].astype(float)
    work["finbert_score"] = pd.to_numeric(work["finbert_score"], errors="coerce")
    work["same_day_ret"] = work["close"].pct_change()
    work["next_day_ret"] = work["same_day_ret"].shift(-1)

    same_day = _pair_correlation(work, "finbert_score", "same_day_ret")
    next_day = _pair_correlation(work, "finbert_score", "next_day_ret")
    too_few = same_day["too_few"] or next_day["too_few"]

    if too_few:
        logger.warning(
            "Too few points to conclude: same_day n=%d, next_day n=%d (minimum recommended=%d)",
            same_day["n"],
            next_day["n"],
            MIN_CORR_SAMPLES,
        )

    return {
        "same_day": same_day,
        "next_day": next_day,
        "too_few": too_few,
    }


def align_price_and_sentiment(
    ohlcv_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    days: int = 30,
    end_date: str | date | None = None,
) -> pd.DataFrame:
    """
    Align trading-day closes with daily FinBERT sentiment over the last `days`
    calendar days, keeping no-news trading days as NaN gaps (never 0).
    """
    if days <= 0:
        raise ValueError("days must be a positive integer")
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame(columns=["trade_date", "close", "finbert_score", "n_articles"])

    prices = ohlcv_df.copy()
    ts = pd.to_datetime(prices["timestamp"], utc=True)
    prices["trade_date"] = ts.dt.tz_convert(IST).dt.date
    prices["close"] = prices["close"].astype(float)
    prices = (
        prices.sort_values("trade_date")
        .drop_duplicates(subset=["trade_date"], keep="last")[["trade_date", "close"]]
    )

    if end_date is not None:
        anchor = pd.to_datetime(end_date).date()
    else:
        anchor = prices["trade_date"].max()

    window_start = anchor - timedelta(days=days - 1)
    prices = prices[(prices["trade_date"] >= window_start) & (prices["trade_date"] <= anchor)]
    if prices.empty:
        return pd.DataFrame(columns=["trade_date", "close", "finbert_score", "n_articles"])

    if sentiment_df is not None and not sentiment_df.empty:
        sent = sentiment_df.copy()
        sent["trade_date"] = pd.to_datetime(sent["trade_date"]).dt.date
        sent["finbert_score"] = pd.to_numeric(sent["finbert_score"], errors="coerce")
        sent = sent.drop_duplicates(subset=["trade_date"], keep="last")[
            ["trade_date", "finbert_score", "n_articles"]
        ]
        aligned = prices.merge(sent, on="trade_date", how="left")
    else:
        aligned = prices.copy()
        aligned["finbert_score"] = np.nan
        aligned["n_articles"] = np.nan

    return aligned.sort_values("trade_date").reset_index(drop=True)


def format_correlation_summary(
    symbol: str,
    corr_stats: dict[str, Any],
    trading_days: int,
    sentiment_days: int,
) -> str:
    """Format descriptive correlation metrics and sample-size warning as readable text."""
    lines = [
        f"=== Sentiment vs Return Correlation ({symbol}) ===",
        f"Trading days in window: {trading_days} | Days with FinBERT sentiment: {sentiment_days}",
        "Note: Correlations below are descriptive only, not predictive.",
    ]
    for label, key in (
        ("Same-day return  corr(sentiment[t], ret[t])  ", "same_day"),
        ("Next-day return  corr(sentiment[t], ret[t+1])", "next_day"),
    ):
        item = corr_stats[key]
        p_str = f"{item['pearson']:+.4f}" if item["pearson"] is not None else "n/a"
        s_str = f"{item['spearman']:+.4f}" if item["spearman"] is not None else "n/a"
        lines.append(
            f"  {label}: Pearson={p_str}, Spearman={s_str}, n={item['n']}"
        )

    if corr_stats["too_few"]:
        lines.append(
            f"WARNING: Too few points to conclude (n < {MIN_CORR_SAMPLES})."
        )
    return "\n".join(lines)


def _render_chart(
    symbol: str,
    aligned_df: pd.DataFrame,
    days: int,
    out_path: Path,
) -> Path:
    """Render close price line (left axis) and FinBERT sentiment bars (right axis) to PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dates = pd.to_datetime(aligned_df["trade_date"])
    closes = aligned_df["close"].astype(float)
    scores = pd.to_numeric(aligned_df["finbert_score"], errors="coerce")

    n_trading = len(aligned_df)
    n_sent = int(scores.notna().sum())

    fig, ax_price = plt.subplots(figsize=(11, 5.2), constrained_layout=True)
    ax_sent = ax_price.twinx()

    # Plot sentiment bars only on trading days with news; no-news days remain blank gaps.
    has_news = scores.notna()
    if has_news.any():
        bar_dates = dates[has_news]
        bar_vals = scores[has_news].to_numpy()
        bar_colors = ["#2ca02c" if v >= 0 else "#d62728" for v in bar_vals]
        ax_sent.bar(
            bar_dates,
            bar_vals,
            width=0.65,
            color=bar_colors,
            alpha=0.55,
            zorder=2,
        )

    ax_sent.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
    ax_sent.set_ylim(-1.05, 1.05)
    ax_sent.set_ylabel("Daily FinBERT Sentiment Score")

    price_line = ax_price.plot(
        dates,
        closes,
        color="#1f77b4",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Close Price",
        zorder=4,
    )
    ax_price.set_ylabel("Close Price (INR)")
    ax_price.set_xlabel("Trading Date (IST)")
    ax_price.grid(True, alpha=0.25, linestyle=":")

    # Keep price line visually above sentiment bars.
    ax_price.set_zorder(ax_sent.get_zorder() + 1)
    ax_price.patch.set_visible(False)

    ax_price.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)

    if n_sent < days:
        coverage_note = (
            f"only {n_sent} sentiment day(s) in {n_trading} trading days / {days}d window; gaps = no news"
        )
    else:
        coverage_note = f"{n_sent} sentiment days; gaps = no news"

    ax_price.set_title(
        f"{symbol} — Close Price vs Daily FinBERT Sentiment ({coverage_note})",
        fontsize=11,
        fontweight="bold",
    )

    legend_handles = [
        price_line[0],
        Patch(facecolor="#2ca02c", alpha=0.55, label="FinBERT >= 0"),
        Patch(facecolor="#d62728", alpha=0.55, label="FinBERT < 0"),
    ]
    ax_price.legend(handles=legend_handles, loc="upper left", frameon=True)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _load_symbol_frames(
    clean_symbol: str,
    bare_symbol: str,
    store: DataStore,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load OHLCV and daily_sentiment frames for symbol from DataStore."""
    ohlcv_df = store.get_ohlcv(clean_symbol)
    if (ohlcv_df is None or ohlcv_df.empty) and bare_symbol != clean_symbol:
        ohlcv_df = store.get_ohlcv(bare_symbol)
    sent_df = store.get_daily_sentiment(bare_symbol)
    return ohlcv_df, sent_df


def plot_sentiment_vs_price(
    symbol: str,
    days: int = 30,
    out_dir: str | Path = "reports",
    *,
    end_date: str | date | None = None,
    store: DataStore | None = None,
) -> dict[str, Any]:
    """
    Load OHLCV closes and daily_sentiment for `symbol` over the last `days`
    calendar days, save `sentiment_vs_price_<SYMBOL>.png`, and compute correlations.
    """
    clean_symbol, bare_symbol = _normalize_symbol(symbol)
    if days <= 0:
        raise ValueError("days must be a positive integer")

    if store is not None:
        ohlcv_df, sent_df = _load_symbol_frames(clean_symbol, bare_symbol, store)
    else:
        with DataStore() as active_store:
            ohlcv_df, sent_df = _load_symbol_frames(clean_symbol, bare_symbol, active_store)

    if ohlcv_df is None or ohlcv_df.empty:
        raise ValueError(f"No OHLCV data found for symbol {clean_symbol!r}")

    aligned = align_price_and_sentiment(
        ohlcv_df, sent_df, days=days, end_date=end_date
    )
    if aligned.empty:
        raise ValueError(
            f"No OHLCV trading days found for {clean_symbol!r} in the requested {days}-day window"
        )

    out_base = Path(out_dir)
    if not out_base.is_absolute():
        out_base = PROJECT_ROOT / out_base
    out_path = out_base / f"sentiment_vs_price_{clean_symbol}.png"

    _render_chart(clean_symbol, aligned, days=days, out_path=out_path)
    corr_stats = compute_sentiment_correlations(aligned)

    n_trading = len(aligned)
    n_sent = int(aligned["finbert_score"].notna().sum())
    summary_text = format_correlation_summary(
        clean_symbol, corr_stats, trading_days=n_trading, sentiment_days=n_sent
    )
    logger.info(
        "Saved plot to %s (%d trading days, %d sentiment days)",
        out_path,
        n_trading,
        n_sent,
    )

    return {
        "symbol": clean_symbol,
        "png_path": str(out_path),
        "days": days,
        "trading_days": n_trading,
        "sentiment_days": n_sent,
        "correlations": corr_stats,
        "summary_text": summary_text,
        "aligned_df": aligned,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for sentiment vs price plotting."""
    parser = argparse.ArgumentParser(
        description="Plot close price vs daily FinBERT sentiment and print return correlations."
    )
    parser.add_argument("symbol", help="Ticker symbol as stored in ohlcv (e.g. RELIANCE).")
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of calendar days in the trailing window (default: 30).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="reports",
        help="Output directory for PNG chart (default: reports).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for sentiment vs price plotting."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return plot_sentiment_vs_price(
        symbol=args.symbol,
        days=args.days,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    result = main()
    print(result["summary_text"])
    print(f"Saved chart: {result['png_path']}")
