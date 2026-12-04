"""
tests/test_aggregate.py

Unit tests for src/nlp/aggregate.py and daily_sentiment aggregation logic.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
import sys
from zoneinfo import ZoneInfo

import mongomock
import pandas as pd
import pytest

import main as app_main
from src.nlp import aggregate

IST = ZoneInfo("Asia/Kolkata")


class _RecordingStore:
    """In-memory stand-in for DataStore implementing ON CONFLICT (symbol, trade_date)."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, date], dict] = {}

    def upsert_daily_sentiment(self, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        count = 0
        for row in df.to_dict(orient="records"):
            key = (str(row["symbol"]).strip().upper(), row["trade_date"])
            self.rows[key] = dict(row)
            count += 1
        return count

    def to_dataframe(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=aggregate.OUTPUT_COLUMNS)
        df = pd.DataFrame(list(self.rows.values()), columns=aggregate.OUTPUT_COLUMNS)
        return df.sort_values(["trade_date", "symbol"]).reset_index(drop=True)


def test_weighted_sentiment_fresh_outweighs_old():
    as_of = datetime(2026, 11, 20, 15, 30, tzinfo=IST)
    fresh_ts = datetime(2026, 11, 20, 15, 30, tzinfo=IST)  # age = 0h -> weight = 1.0
    old_ts = datetime(2026, 11, 20, 9, 30, tzinfo=IST)     # age = 6h -> weight = 0.5

    score = aggregate.weighted_sentiment(
        [(fresh_ts, 1.0), (old_ts, -1.0)],
        as_of=as_of,
        half_life_hours=6.0,
    )
    # (1.0 * 1.0 + 0.5 * -1.0) / 1.5 = 1/3
    assert score == pytest.approx(1.0 / 3.0)
    assert score > 0.0  # Fresh positive article outweighs older negative one.


def test_weighted_sentiment_equal_age_gives_plain_mean():
    as_of = datetime(2026, 11, 20, 15, 30, tzinfo=IST)
    ts = datetime(2026, 11, 20, 12, 30, tzinfo=IST)

    score = aggregate.weighted_sentiment(
        [(ts, 0.8), (ts, 0.2), (ts, -0.4)],
        as_of=as_of,
        half_life_hours=6.0,
    )
    assert score == pytest.approx((0.8 + 0.2 - 0.4) / 3.0)


def test_weighted_sentiment_ignores_items_after_as_of_and_empty():
    as_of = datetime(2026, 11, 20, 15, 30, tzinfo=IST)
    before_ts = datetime(2026, 11, 20, 14, 30, tzinfo=IST)
    after_ts = datetime(2026, 11, 20, 15, 31, tzinfo=IST)  # 1 minute after cutoff

    score = aggregate.weighted_sentiment(
        [(before_ts, 0.4), (after_ts, -0.9)],
        as_of=as_of,
        half_life_hours=6.0,
    )
    assert score == pytest.approx(0.4)

    assert aggregate.weighted_sentiment([(after_ts, 0.9)], as_of=as_of) is None
    assert aggregate.weighted_sentiment([], as_of=as_of) is None


def test_compute_daily_sentiment_no_lookahead_and_no_articles_gives_no_row():
    coll = mongomock.MongoClient()["stockx_test"]["news_articles"]
    coll.insert_many(
        [
            # Inside window [2026-11-18 15:30 IST, 2026-11-20 15:30 IST]
            # Naive IST string -> treated as Asia/Kolkata
            {
                "url": "https://ex/1",
                "published_ist": "2026-11-20T15:30:00",
                "ticker": ["RELIANCE", "TCS.NS"],
                "sentiment": {"finbert": {"score": 0.6}, "vader": {"compound": 0.5}},
            },
            # Exactly 1 minute AFTER 15:30 IST -> MUST be excluded (no look-ahead)
            {
                "url": "https://ex/2",
                "published_ist": "2026-11-20T15:31:00+05:30",
                "ticker": ["RELIANCE", "INFY"],
                "sentiment": {"finbert": {"score": -0.9}, "vader": {"compound": -0.8}},
            },
            # Legacy UTC published_at (naive UTC 04:00 == 09:30 IST on 2026-11-20, age=6h)
            {
                "url": "https://ex/3",
                "published_at": datetime(2026, 11, 20, 4, 0, 0),
                "tickers": ["TCS"],
                "sentiment": {"finbert": {"score": 0.0}, "vader": {"compound": -0.1}},
            },
            # Outside lookback (50h before 2026-11-20 15:30 -> 2026-11-18 13:30 IST)
            {
                "url": "https://ex/4",
                "published_ist": datetime(2026, 11, 18, 13, 30, 0),
                "ticker": ["HDFCBANK"],
                "sentiment": {"finbert": {"score": 0.7}, "vader": {"compound": 0.7}},
            },
        ]
    )

    df = aggregate.compute_daily_sentiment(
        "2026-11-20", half_life_hours=6.0, lookback_hours=48, collection=coll
    )

    # INFY only appeared after as_of and HDFCBANK only outside lookback -> neither has a row
    assert list(df["symbol"]) == ["RELIANCE", "TCS"]
    assert list(df["trade_date"]) == [date(2026, 11, 20), date(2026, 11, 20)]

    rel = df[df["symbol"] == "RELIANCE"].iloc[0]
    assert rel["n_articles"] == 1
    assert rel["finbert_score"] == pytest.approx(0.6)
    assert rel["vader_score"] == pytest.approx(0.5)

    tcs = df[df["symbol"] == "TCS"].iloc[0]
    assert tcs["n_articles"] == 2
    # Fresh (age=0h -> w=1.0, score=0.6) + 6h old (w=0.5, score=0.0) => 0.6/1.5 = 0.4
    assert tcs["finbert_score"] == pytest.approx(0.4)
    # VADER: (1.0*0.5 + 0.5*-0.1) / 1.5 = 0.45 / 1.5 = 0.3
    assert tcs["vader_score"] == pytest.approx(0.3)

    # Empty day produces 0 rows (never fabricated 0s)
    empty_df = aggregate.compute_daily_sentiment("2026-11-25", collection=coll)
    assert empty_df.empty
    assert list(empty_df.columns) == aggregate.OUTPUT_COLUMNS


def test_run_same_ds_twice_is_idempotent_and_skips_weekends():
    coll = mongomock.MongoClient()["stockx_test"]["news_articles"]
    coll.insert_one(
        {
            "url": "https://ex/1",
            "published_ist": datetime(2026, 11, 20, 12, 0, tzinfo=IST),
            "ticker": ["SBIN"],
            "sentiment": {"finbert": {"score": 0.4}, "vader": {"compound": 0.3}},
        }
    )
    store = _RecordingStore()

    # 2026-11-20 is Friday (trading day)
    n1 = aggregate.run("2026-11-20", collection=coll, store=store)
    snap1 = store.to_dataframe()
    n2 = aggregate.run("2026-11-20", collection=coll, store=store)
    snap2 = store.to_dataframe()

    assert n1 == 1
    assert n2 == 1
    assert len(snap2) == 1
    assert snap1.equals(snap2)

    # 2026-11-21 is Saturday -> skipped via is_trading_day
    weekend_n = aggregate.run("2026-11-21", collection=coll, store=store)
    assert weekend_n == 0
    assert len(store.to_dataframe()) == 1


def test_main_cli_compute_sentiment_wires_arguments(monkeypatch):
    captured = {}

    def fake_run_range(start, end, **kwargs):
        captured["start"] = start
        captured["end"] = end
        captured["kwargs"] = kwargs
        return {start: 2}

    monkeypatch.setattr(aggregate, "run_range", fake_run_range)
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "compute-sentiment", "--start", "2026-11-18", "--end", "2026-11-20"],
    )
    app_main.main()

    assert captured["start"] == "2026-11-18"
    assert captured["end"] == "2026-11-20"
