"""
tests/test_indicators.py

Unit tests for src/analytics/indicators.py.

All tests use hand-constructed, deterministic series so the expected values
can be verified mentally or with a calculator — no network or database needed.

Run:
    pytest tests/test_indicators.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.indicators import (
    bollinger,
    compute_indicators,
    macd,
    rsi,
    sma,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ohlcv(
    prices: list[float],
    symbol: str = "TEST",
    start: str = "2024-01-01",
) -> pd.DataFrame:
    """
    Build a minimal OHLCV DataFrame from a list of close prices.
    Timestamps are daily UTC, sorted ascending.
    """
    dates = pd.date_range(start, periods=len(prices), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "symbol": symbol,
            "timestamp": dates,
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": 1_000_000,
        }
    )


# ---------------------------------------------------------------------------
# sma()
# ---------------------------------------------------------------------------


class TestSMA:
    def test_ma20_equals_manual_mean(self):
        """
        MA20 at index 19 must equal the arithmetic mean of the first 20 prices.
        Hand-computable: mean([1, 2, …, 20]) = 10.5
        """
        prices = list(range(1, 101))  # 100 days: 1 … 100
        close = pd.Series(prices, dtype=float)

        result = sma(close, 20)

        expected = sum(range(1, 21)) / 20  # 10.5
        assert np.isclose(result.iloc[19], expected), (
            f"MA20 at index 19: expected {expected}, got {result.iloc[19]}"
        )

    def test_sma_warm_up_period(self):
        """First n-1 values must be NaN, n-th value must be finite."""
        close = pd.Series(range(1, 60), dtype=float)
        result = sma(close, 20)

        assert result.iloc[:19].isna().all(), "Indices 0-18 should be NaN"
        assert pd.notna(result.iloc[19]), "Index 19 should be the first valid value"

    def test_sma_constant_series(self):
        """SMA of a constant series equals the constant."""
        close = pd.Series([42.0] * 50)
        result = sma(close, 20)
        assert np.isclose(result.iloc[19:].dropna(), 42.0).all()

    def test_ma50_equals_manual_mean(self):
        """MA50 at index 49 must equal mean([1, 2, …, 50]) = 25.5."""
        prices = list(range(1, 101))
        close = pd.Series(prices, dtype=float)
        result = sma(close, 50)
        expected = sum(range(1, 51)) / 50  # 25.5
        assert np.isclose(result.iloc[49], expected)


# ---------------------------------------------------------------------------
# rsi()
# ---------------------------------------------------------------------------


class TestRSI:
    def test_strictly_rising_gives_rsi_100(self):
        """
        A series where every day is strictly higher than the previous one has
        zero losses → avg_loss = 0 → RSI = 100.
        """
        prices = list(range(1, 51))  # 1, 2, 3, … 50
        close = pd.Series(prices, dtype=float)
        result = rsi(close, 14)

        # After the warm-up (index 14+) every value should be 100.
        valid = result.iloc[14:].dropna()
        assert (valid == 100.0).all(), (
            f"Rising series should give RSI=100 everywhere; got:\n{valid}"
        )

    def test_strictly_falling_gives_rsi_0(self):
        """
        A strictly falling series has zero gains → RSI → 0.
        """
        prices = list(range(50, 0, -1))  # 50, 49, … 1
        close = pd.Series(prices, dtype=float)
        result = rsi(close, 14)
        valid = result.iloc[14:].dropna()
        assert (valid == 0.0).all(), (
            f"Falling series should give RSI=0 everywhere; got:\n{valid}"
        )

    def test_rsi_warm_up_is_nan(self):
        """First *period* values must be NaN."""
        close = pd.Series(range(1, 60), dtype=float)
        result = rsi(close, 14)
        assert result.iloc[:14].isna().all()

    def test_rsi_bounded_0_100(self):
        """RSI must always be in [0, 100]."""
        rng = np.random.default_rng(42)
        prices = 100 + np.cumsum(rng.normal(0, 1, 200))
        close = pd.Series(prices)
        result = rsi(close, 14).dropna()
        assert (result >= 0).all() and (result <= 100).all()


# ---------------------------------------------------------------------------
# macd()
# ---------------------------------------------------------------------------


class TestMACD:
    def test_flat_series_gives_macd_zero(self):
        """
        On a constant-price series every EMA equals the constant, so MACD
        line, signal line, and histogram are all 0.
        """
        close = pd.Series([100.0] * 100)
        result = macd(close, 12, 26, 9)

        assert np.allclose(result["macd"], 0.0, atol=1e-10), (
            "MACD line should be 0 for a flat series"
        )
        assert np.allclose(result["macd_signal"], 0.0, atol=1e-10)
        assert np.allclose(result["macd_hist"], 0.0, atol=1e-10)

    def test_macd_columns_present(self):
        close = pd.Series(range(1, 60), dtype=float)
        result = macd(close)
        assert set(result.columns) == {"macd", "macd_signal", "macd_hist"}

    def test_histogram_is_macd_minus_signal(self):
        """macd_hist must always equal macd - macd_signal (by definition)."""
        rng = np.random.default_rng(7)
        prices = 100 + np.cumsum(rng.normal(0, 1, 150))
        close = pd.Series(prices)
        result = macd(close)
        diff = result["macd"] - result["macd_signal"]
        assert np.allclose(diff, result["macd_hist"], atol=1e-12)

    def test_macd_index_aligned_with_input(self):
        """Output index must match the input Series index."""
        close = pd.Series(range(1, 60), dtype=float, index=range(100, 159))
        result = macd(close)
        assert list(result.index) == list(close.index)


# ---------------------------------------------------------------------------
# bollinger()
# ---------------------------------------------------------------------------


class TestBollinger:
    def test_bollinger_columns_present(self):
        close = pd.Series([100.0] * 50)
        result = bollinger(close, 20, 2)
        assert set(result.columns) == {"bb_upper", "bb_middle", "bb_lower"}

    def test_bb_middle_equals_sma20(self):
        """bb_middle must equal the 20-day SMA."""
        prices = list(range(1, 101))
        close = pd.Series(prices, dtype=float)
        result = bollinger(close, 20, 2)
        expected_mid = sma(close, 20)
        assert np.allclose(
            result["bb_middle"].dropna(), expected_mid.dropna(), atol=1e-10
        )

    def test_bb_upper_above_lower(self):
        """Upper band must always be ≥ lower band (equality only on flat series)."""
        rng = np.random.default_rng(99)
        prices = 100 + np.cumsum(rng.normal(0, 1, 100))
        close = pd.Series(prices)
        result = bollinger(close, 20, 2).dropna()
        assert (result["bb_upper"] >= result["bb_lower"]).all()

    def test_flat_series_bands_collapse(self):
        """
        A completely flat series has zero std → upper == middle == lower.
        """
        close = pd.Series([50.0] * 50)
        result = bollinger(close, 20, 2)
        valid = result.iloc[19:]
        assert np.allclose(valid["bb_upper"], 50.0, atol=1e-10)
        assert np.allclose(valid["bb_lower"], 50.0, atol=1e-10)


# ---------------------------------------------------------------------------
# compute_indicators()
# ---------------------------------------------------------------------------


class TestComputeIndicators:
    def _make_long_ohlcv(self, n: int = 80, symbol: str = "TSYM") -> pd.DataFrame:
        prices = [float(100 + i) for i in range(n)]
        return _make_ohlcv(prices, symbol=symbol)

    def test_output_columns_match_migration(self):
        """Output columns must exactly match the technical_indicators schema."""
        expected_cols = {
            "symbol", "timestamp",
            "sma_20", "sma_50", "sma_200",
            "rsi_14",
            "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_middle", "bb_lower",
        }
        df = self._make_long_ohlcv()
        target = df["timestamp"].iloc[-1].date()
        result = compute_indicators(df, target)
        assert set(result.columns) == expected_cols

    def test_returns_only_target_date_rows(self):
        """compute_indicators must return exactly the rows for target_date."""
        df = self._make_long_ohlcv(80, "TSYM")
        # Pick a date in the middle of history.
        target_ts = df["timestamp"].iloc[60]
        target_date = target_ts.date()
        result = compute_indicators(df, target_date)

        assert len(result) == 1
        assert result.iloc[0]["symbol"] == "TSYM"
        assert pd.to_datetime(result.iloc[0]["timestamp"]).date() == target_date

    def test_sma_200_is_null(self):
        """sma_200 must be NULL (None) — intentionally out of scope."""
        df = self._make_long_ohlcv()
        target = df["timestamp"].iloc[-1].date()
        result = compute_indicators(df, target)
        assert result["sma_200"].isna().all(), "sma_200 must be NULL"

    def test_multiple_symbols(self):
        """One output row per symbol that has data on target_date."""
        df_a = _make_ohlcv([float(100 + i) for i in range(80)], symbol="AAA")
        df_b = _make_ohlcv([float(200 + i) for i in range(80)], symbol="BBB")
        df = pd.concat([df_a, df_b], ignore_index=True)
        target = df["timestamp"].iloc[79].date()
        result = compute_indicators(df, target)

        assert len(result) == 2
        assert set(result["symbol"]) == {"AAA", "BBB"}

    def test_empty_dataframe_returns_empty(self):
        """compute_indicators on an empty DataFrame returns an empty DataFrame."""
        result = compute_indicators(pd.DataFrame(), "2024-06-01")
        assert result.empty

    def test_missing_target_date_returns_empty(self):
        """When no symbol has data on target_date, return empty DataFrame."""
        df = self._make_long_ohlcv()
        result = compute_indicators(df, "1990-01-01")
        assert result.empty

    # -----------------------------------------------------------------------
    # NO LOOK-AHEAD bias
    # -----------------------------------------------------------------------

    def test_no_look_ahead_changing_future_does_not_alter_past(self):
        """
        CRITICAL anti-regression test for look-ahead bias.

        Strategy:
          1. Compute MA20 for a baseline series at index 25.
          2. Modify prices at index 30 and beyond (the "future").
          3. Recompute MA20 at index 25.
          4. The value at index 25 must be identical.

        If there were look-ahead bias, changing future prices would somehow
        influence past indicator values — silently corrupting Phase 2 models.
        """
        prices = [float(100 + i) for i in range(60)]
        close_baseline = pd.Series(prices, dtype=float)
        result_baseline = sma(close_baseline, 20)
        value_at_25 = result_baseline.iloc[25]

        # Alter prices at index 30 and beyond drastically.
        prices_altered = prices.copy()
        for i in range(30, 60):
            prices_altered[i] = 999_999.0
        close_altered = pd.Series(prices_altered, dtype=float)
        result_altered = sma(close_altered, 20)

        assert np.isclose(result_altered.iloc[25], value_at_25), (
            "Look-ahead detected: changing future prices altered past SMA value. "
            f"Expected {value_at_25}, got {result_altered.iloc[25]}"
        )

    def test_no_look_ahead_rsi(self):
        """Changing prices after index 30 must not alter RSI at index 25."""
        prices = list(range(1, 61))
        rsi_baseline = rsi(pd.Series(prices, dtype=float), 14)
        value_at_25 = rsi_baseline.iloc[25]

        prices_future = prices.copy()
        for i in range(30, 60):
            prices_future[i] = 0.0  # drastic drop in the "future"
        rsi_altered = rsi(pd.Series(prices_future, dtype=float), 14)

        assert np.isclose(rsi_altered.iloc[25], value_at_25, rtol=1e-9), (
            f"Look-ahead in RSI: expected {value_at_25}, got {rsi_altered.iloc[25]}"
        )

    def test_no_look_ahead_via_compute_indicators(self):
        """
        End-to-end look-ahead check through compute_indicators.

        Compute indicators for day 50 using history[0:51], then repeat with
        history[0:51] but with day 60's close inflated to 1e6.  The day-50
        row must be unchanged.
        """
        prices = [float(100 + i) for i in range(80)]
        df = _make_ohlcv(prices, symbol="LATEST")
        target_date = df["timestamp"].iloc[50].date()

        # Baseline: history up to day 50 only.
        result_base = compute_indicators(df.iloc[:51], target_date)
        sma20_base = result_base["sma_20"].iloc[0]

        # "Future pollution": keep the same subset but append extreme future row.
        future_row = df.iloc[[60]].copy()
        future_row["close"] = 1_000_000.0
        df_polluted = pd.concat([df.iloc[:51], future_row], ignore_index=True)
        result_polluted = compute_indicators(df_polluted, target_date)
        sma20_polluted = result_polluted["sma_20"].iloc[0]

        assert np.isclose(sma20_base, sma20_polluted), (
            f"Look-ahead bias via compute_indicators: "
            f"expected {sma20_base}, got {sma20_polluted}"
        )

