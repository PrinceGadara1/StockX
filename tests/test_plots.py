"""
tests/test_plots.py

Unit tests for src/nlp/plots.py using synthetic price/sentiment series and Agg backend.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import logging

import matplotlib
import numpy as np
import pandas as pd
import pytest

from src.nlp import plots


class _FakeStore:
    def __init__(self, ohlcv_df: pd.DataFrame, sent_df: pd.DataFrame) -> None:
        self._ohlcv_df = ohlcv_df
        self._sent_df = sent_df

    def get_ohlcv(self, symbol: str) -> pd.DataFrame:
        return self._ohlcv_df.copy()

    def get_daily_sentiment(self, symbol: str) -> pd.DataFrame:
        return self._sent_df.copy()


def test_compute_sentiment_correlations_known_series():
    # Construct closes so same_day_ret[t] == 0.01 * finbert_score[t] for t >= 1
    # (exact linear positive correlation = +1.0 for same-day return).
    # Choose alternating/shifted returns so next-day correlation is -1.0.
    scores = [0.1, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6, 0.3, -0.3, 0.5, -0.5, 0.2]
    closes = [100.0]
    for s in scores[1:]:
        closes.append(closes[-1] * (1.0 + 0.01 * s))

    start_dt = date(2026, 11, 2)
    df = pd.DataFrame(
        {
            "trade_date": [start_dt + timedelta(days=i) for i in range(len(scores))],
            "close": closes,
            "finbert_score": scores,
        }
    )

    stats = plots.compute_sentiment_correlations(df)

    # First row has NaN same_day_ret -> 11 valid same-day pairs; last row has NaN next_day_ret -> 11 pairs.
    assert stats["too_few"] is False
    assert stats["same_day"]["n"] == 11
    assert stats["same_day"]["pearson"] == pytest.approx(1.0, abs=1e-9)
    assert stats["same_day"]["spearman"] == pytest.approx(1.0, abs=1e-9)

    assert stats["next_day"]["n"] == 11
    # Compute expected Pearson on the exact aligned pairs for next-day return.
    expected_x = np.array(scores[:-1], dtype=float)
    expected_y = np.array([0.01 * s for s in scores[1:]], dtype=float)
    expected_r = float(np.corrcoef(expected_x, expected_y)[0, 1])
    assert stats["next_day"]["pearson"] == pytest.approx(expected_r, abs=1e-9)


def test_n_less_than_10_emits_warning(caplog):
    start_dt = date(2026, 11, 10)
    df = pd.DataFrame(
        {
            "trade_date": [start_dt + timedelta(days=i) for i in range(6)],
            "close": [100.0, 101.0, 100.5, 102.0, 101.0, 103.0],
            "finbert_score": [0.1, 0.4, -0.2, 0.5, -0.3, 0.6],
        }
    )

    with caplog.at_level(logging.WARNING):
        stats = plots.compute_sentiment_correlations(df)

    assert stats["too_few"] is True
    assert stats["same_day"]["n"] == 5
    assert stats["next_day"]["n"] == 5
    assert "too few points to conclude" in caplog.text.lower()

    summary = plots.format_correlation_summary(
        "RELIANCE", stats, trading_days=6, sentiment_days=6
    )
    assert "Too few points to conclude" in summary


def test_no_news_days_remain_gaps_and_plot_uses_agg(tmp_path, monkeypatch):
    assert matplotlib.get_backend().lower() == "agg"

    # 10 trading days of OHLCV (with 18:30 UTC timestamps representing IST midnight).
    base_utc = datetime(2026, 10, 26, 18, 30, tzinfo=timezone.utc)
    ohlcv_rows = [
        {
            "symbol": "RELIANCE",
            "timestamp": base_utc + timedelta(days=i),
            "close": 1300.0 + i * 5.0,
        }
        for i in range(10)
    ]
    ohlcv_df = pd.DataFrame(ohlcv_rows)

    # Only 3 days have daily_sentiment (7 trading days have NO news -> must be NaN gaps).
    sent_df = pd.DataFrame(
        [
            {"symbol": "RELIANCE", "trade_date": date(2026, 10, 27), "finbert_score": 0.65, "n_articles": 2},
            {"symbol": "RELIANCE", "trade_date": date(2026, 10, 30), "finbert_score": -0.45, "n_articles": 1},
            {"symbol": "RELIANCE", "trade_date": date(2026, 11, 4), "finbert_score": 0.25, "n_articles": 3},
        ]
    )

    bar_call_lengths: list[int] = []
    orig_bar = matplotlib.axes.Axes.bar

    def _spy_bar(self, x, height, *args, **kwargs):
        bar_call_lengths.append(len(x))
        return orig_bar(self, x, height, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "bar", _spy_bar)

    fake_store = _FakeStore(ohlcv_df, sent_df)
    res = plots.plot_sentiment_vs_price(
        "RELIANCE", days=30, out_dir=tmp_path, store=fake_store
    )

    aligned = res["aligned_df"]
    assert len(aligned) == 10
    assert res["trading_days"] == 10
    assert res["sentiment_days"] == 3
    # No-news trading days must stay NaN, never fabricated as 0.0.
    assert int(aligned["finbert_score"].isna().sum()) == 7
    assert (aligned["finbert_score"] == 0.0).sum() == 0
    # Only the 3 days with news were passed to Axes.bar (the other 7 remain gaps).
    assert bar_call_lengths == [3]

    png_path = tmp_path / "sentiment_vs_price_RELIANCE.png"
    assert res["png_path"] == str(png_path)
    assert png_path.exists() and png_path.stat().st_size > 0
    assert res["correlations"]["too_few"] is True
