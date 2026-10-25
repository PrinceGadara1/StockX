"""
tests/test_compute_indicators.py

Sanity checks for the analytics logic using synthetic OHLCV data — this
does NOT require network access or yfinance, so it can run anywhere,
anytime, and verifies the math independently of whether Yahoo's API is
reachable.

Run directly:
    python -m tests.test_compute_indicators
"""

import numpy as np
import pandas as pd

from src.analytics.compute_indicators import (
    compute_stock_metrics,
    compute_sharpe_ratio,
    build_correlation_matrix,
    build_summary,
)


def make_synthetic_stock(seed: int, n_days: int = 300, start_price: float = 100.0) -> pd.DataFrame:
    """Generate a fake but realistic-shaped OHLCV DataFrame for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="B")  # business days

    daily_returns = rng.normal(loc=0.0005, scale=0.015, size=n_days)
    prices = start_price * np.cumprod(1 + daily_returns)

    df = pd.DataFrame({
        "date": dates,
        "open": prices * 0.995,
        "high": prices * 1.01,
        "low": prices * 0.99,
        "close": prices,
        "adj_close": prices,
        "volume": rng.integers(1_000_000, 5_000_000, size=n_days),
    })
    return df


def test_sma_columns_exist_and_are_numeric():
    df = make_synthetic_stock(seed=1)
    result = compute_stock_metrics(df)
    for window in (20, 50, 200):
        col = f"sma_{window}"
        assert col in result.columns, f"missing column {col}"
        assert pd.api.types.is_numeric_dtype(result[col])
    print("test_sma_columns_exist_and_are_numeric: PASS")


def test_sma_first_valid_value_matches_manual_mean():
    """SMA-20's first non-NaN value should equal the mean of the first 20 prices."""
    df = make_synthetic_stock(seed=2)
    result = compute_stock_metrics(df)
    expected = df["adj_close"].iloc[:20].mean()
    actual = result["sma_20"].iloc[19]
    assert np.isclose(actual, expected), f"expected {expected}, got {actual}"
    print("test_sma_first_valid_value_matches_manual_mean: PASS")


def test_daily_return_matches_manual_calculation():
    df = make_synthetic_stock(seed=3)
    result = compute_stock_metrics(df)
    manual_return = (df["adj_close"].iloc[5] - df["adj_close"].iloc[4]) / df["adj_close"].iloc[4]
    assert np.isclose(result["daily_return"].iloc[5], manual_return)
    print("test_daily_return_matches_manual_calculation: PASS")


def test_rolling_volatility_window_size():
    df = make_synthetic_stock(seed=4)
    result = compute_stock_metrics(df)
    # First 30 rows of daily_return depend on pct_change (1 NaN) + 30-day
    # rolling std, so the first valid volatility value appears at index 30.
    assert result["rolling_volatility_30d"].iloc[:30].isna().all()
    assert not pd.isna(result["rolling_volatility_30d"].iloc[30])
    print("test_rolling_volatility_window_size: PASS")


def test_sharpe_ratio_is_finite_for_normal_data():
    df = make_synthetic_stock(seed=5)
    result = compute_stock_metrics(df)
    sharpe = compute_sharpe_ratio(result["daily_return"])
    assert np.isfinite(sharpe), "Sharpe ratio should be a finite number for non-degenerate data"
    print(f"test_sharpe_ratio_is_finite_for_normal_data: PASS (sharpe={sharpe:.3f})")


def test_sharpe_ratio_handles_zero_volatility():
    """A flat (zero-volatility) return series should not raise — should return NaN."""
    flat_returns = pd.Series([0.0] * 50)
    sharpe = compute_sharpe_ratio(flat_returns)
    assert np.isnan(sharpe)
    print("test_sharpe_ratio_handles_zero_volatility: PASS")


def test_correlation_matrix_shape_and_diagonal():
    stocks = {
        f"STOCK_{i}": compute_stock_metrics(make_synthetic_stock(seed=i))
        for i in range(5)
    }
    corr = build_correlation_matrix(stocks)
    assert corr.shape == (5, 5)
    # Every stock should correlate perfectly with itself.
    assert np.allclose(np.diag(corr.values), 1.0)
    print("test_correlation_matrix_shape_and_diagonal: PASS")


def test_summary_has_one_row_per_stock():
    stocks = {
        f"STOCK_{i}": compute_stock_metrics(make_synthetic_stock(seed=i))
        for i in range(5)
    }
    summary = build_summary(stocks)
    assert len(summary) == 5
    assert set(["ticker", "adj_close", "sma_20", "sma_50", "sma_200",
                "daily_return", "rolling_volatility_30d"]).issubset(summary.columns)
    print("test_summary_has_one_row_per_stock: PASS")


def run_all_tests():
    test_fns = [
        test_sma_columns_exist_and_are_numeric,
        test_sma_first_valid_value_matches_manual_mean,
        test_daily_return_matches_manual_calculation,
        test_rolling_volatility_window_size,
        test_sharpe_ratio_is_finite_for_normal_data,
        test_sharpe_ratio_handles_zero_volatility,
        test_correlation_matrix_shape_and_diagonal,
        test_summary_has_one_row_per_stock,
    ]
    print(f"Running {len(test_fns)} tests...\n")
    for fn in test_fns:
        fn()
    print("\nAll tests passed.")


if __name__ == "__main__":
    run_all_tests()
