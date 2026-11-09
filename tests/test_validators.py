"""
tests/test_validators.py

Unit tests for data quality validation checks using synthetic data (no network).
Every check has at least one passing case and one failing case.
"""

from typing import Any
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.quality.validators import (
    DataQualityError,
    ValidationResult,
    raise_if_failed,
    run_fundamentals_checks,
    run_news_checks,
    run_ohlcv_checks,
)


# ---------------------------------------------------------------------------
# Synthetic test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_ohlcv_df() -> pd.DataFrame:
    """Synthetic OHLCV DataFrame meeting all validation rules."""
    return pd.DataFrame([
        {
            "symbol": "RELIANCE",
            "timestamp": "2026-11-06",
            "open": 2500.0,
            "high": 2550.0,
            "low": 2480.0,
            "close": 2520.0,
            "volume": 100000,
        },
        {
            "symbol": "TCS",
            "timestamp": "2026-11-06",
            "open": 3500.0,
            "high": 3550.0,
            "low": 3480.0,
            "close": 3520.0,
            "volume": 80000,
        },
    ])


@pytest.fixture
def valid_fundamentals_df() -> pd.DataFrame:
    """Synthetic fundamentals DataFrame meeting all validation rules."""
    return pd.DataFrame([
        {
            "symbol": "RELIANCE",
            "market_cap": 1700000.0,
            "pe_ratio": 25.4,
            "pb_ratio": 2.1,
        },
        {
            "symbol": "TCS",
            "market_cap": 1300000.0,
            "pe_ratio": None,  # Loss-making or unlisted PE can be null
            "pb_ratio": 11.2,
        },
    ])


@pytest.fixture
def valid_news_articles() -> list[dict[str, Any]]:
    """Synthetic news articles list meeting all validation rules."""
    return [
        {
            "title": "Reliance Q2 Results Announced",
            "url": "https://moneycontrol.com/news/1",
            "published_at": "2026-11-06T10:00:00+05:30",
            "source": "Moneycontrol",
        },
        {
            "title": "TCS Signs Major Cloud Deal",
            "url": "https://economictimes.indiatimes.com/news/2",
            "published_at": "2026-11-06T11:00:00+05:30",
            "source": "ET Markets",
        },
        {
            "title": "Market Wrap: Nifty Hits Fresh High",
            "url": "https://business-standard.com/news/3",
            "published_at": "2026-11-06T12:00:00+05:30",
            "source": "Business Standard",
        },
    ]


def _get_result(results: list[ValidationResult], name: str) -> ValidationResult:
    """Helper to retrieve a specific ValidationResult by name."""
    matching = [r for r in results if r.name == name]
    assert len(matching) == 1, f"Expected exactly one result for '{name}', found {len(matching)}"
    return matching[0]


# ---------------------------------------------------------------------------
# OHLCV Checks: Passing and Failing Cases
# ---------------------------------------------------------------------------

def test_ohlcv_row_count_positive_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_row_count_positive")
    assert r.passed is True
    assert "2 row(s)" in r.details


def test_ohlcv_row_count_positive_fail():
    empty_df = pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    results = run_ohlcv_checks(empty_df, expected_date="2026-11-06", expected_symbols=["RELIANCE"])
    r = _get_result(results, "ohlcv_row_count_positive")
    assert r.passed is False
    assert "empty" in r.details.lower()


def test_ohlcv_no_nan_close_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_no_nan_close")
    assert r.passed is True


def test_ohlcv_no_nan_close_fail(valid_ohlcv_df: pd.DataFrame):
    df = valid_ohlcv_df.copy()
    df.loc[0, "close"] = np.nan
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_no_nan_close")
    assert r.passed is False
    assert "1 NaN" in r.details


def test_ohlcv_timestamps_match_date_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_timestamps_match_date")
    assert r.passed is True


def test_ohlcv_timestamps_match_date_fail(valid_ohlcv_df: pd.DataFrame):
    df = valid_ohlcv_df.copy()
    df.loc[0, "timestamp"] = "2026-11-05"  # Yesterday's date
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_timestamps_match_date")
    assert r.passed is False
    assert "2026-11-05" in r.details


def test_ohlcv_high_gte_low_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_high_gte_low")
    assert r.passed is True


def test_ohlcv_high_gte_low_fail(valid_ohlcv_df: pd.DataFrame):
    df = valid_ohlcv_df.copy()
    df.loc[0, "high"] = 2400.0  # low is 2480.0
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_high_gte_low")
    assert r.passed is False
    assert "high < low" in r.details


def test_ohlcv_high_gte_open_close_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_high_gte_open_close")
    assert r.passed is True


def test_ohlcv_high_gte_open_close_fail(valid_ohlcv_df: pd.DataFrame):
    df = valid_ohlcv_df.copy()
    df.loc[0, "high"] = 2490.0  # open is 2500.0, close is 2520.0
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_high_gte_open_close")
    assert r.passed is False
    assert "high < open or high < close" in r.details


def test_ohlcv_low_lte_open_close_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_low_lte_open_close")
    assert r.passed is True


def test_ohlcv_low_lte_open_close_fail(valid_ohlcv_df: pd.DataFrame):
    df = valid_ohlcv_df.copy()
    df.loc[0, "low"] = 2530.0  # open is 2500.0, close is 2520.0
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_low_lte_open_close")
    assert r.passed is False
    assert "low > open or low > close" in r.details


def test_ohlcv_volume_non_negative_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_volume_non_negative")
    assert r.passed is True


def test_ohlcv_volume_non_negative_fail(valid_ohlcv_df: pd.DataFrame):
    df = valid_ohlcv_df.copy()
    df.loc[0, "volume"] = -500
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_volume_non_negative")
    assert r.passed is False
    assert "volume < 0" in r.details


def test_ohlcv_no_duplicate_symbol_timestamp_pass(valid_ohlcv_df: pd.DataFrame):
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_no_duplicate_symbol_timestamp")
    assert r.passed is True


def test_ohlcv_no_duplicate_symbol_timestamp_fail(valid_ohlcv_df: pd.DataFrame):
    df = pd.concat([valid_ohlcv_df, valid_ohlcv_df.iloc[[0]]], ignore_index=True)
    results = run_ohlcv_checks(df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_no_duplicate_symbol_timestamp")
    assert r.passed is False
    assert "duplicate" in r.details.lower()


def test_ohlcv_symbol_coverage_pass(valid_ohlcv_df: pd.DataFrame):
    # 2/2 = 100% coverage >= 90% default threshold
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "ohlcv_symbol_coverage")
    assert r.passed is True
    assert "100.0%" in r.details


def test_ohlcv_symbol_coverage_fail(valid_ohlcv_df: pd.DataFrame):
    # 2/5 = 40% coverage < 90% threshold
    expected = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    results = run_ohlcv_checks(valid_ohlcv_df, expected_date="2026-11-06", expected_symbols=expected)
    r = _get_result(results, "ohlcv_symbol_coverage")
    assert r.passed is False
    assert "< threshold" in r.details


# ---------------------------------------------------------------------------
# Fundamentals Checks: Passing and Failing Cases
# ---------------------------------------------------------------------------

def test_fundamentals_market_cap_positive_pass(valid_fundamentals_df: pd.DataFrame):
    results = run_fundamentals_checks(valid_fundamentals_df, expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "fundamentals_market_cap_positive")
    assert r.passed is True


def test_fundamentals_market_cap_positive_fail(valid_fundamentals_df: pd.DataFrame):
    df = valid_fundamentals_df.copy()
    df.loc[0, "market_cap"] = -100.0
    results = run_fundamentals_checks(df, expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "fundamentals_market_cap_positive")
    assert r.passed is False
    assert "market_cap <= 0" in r.details


def test_fundamentals_pe_pb_non_negative_pass(valid_fundamentals_df: pd.DataFrame):
    # None in pe_ratio is permitted per 'pe/pb null or >= 0'
    results = run_fundamentals_checks(valid_fundamentals_df, expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "fundamentals_pe_pb_non_negative")
    assert r.passed is True


def test_fundamentals_pe_pb_non_negative_fail_pe(valid_fundamentals_df: pd.DataFrame):
    df = valid_fundamentals_df.copy()
    df.loc[0, "pe_ratio"] = -15.2
    results = run_fundamentals_checks(df, expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "fundamentals_pe_pb_non_negative")
    assert r.passed is False
    assert "pe_ratio < 0" in r.details


def test_fundamentals_pe_pb_non_negative_fail_pb(valid_fundamentals_df: pd.DataFrame):
    df = valid_fundamentals_df.copy()
    df.loc[0, "pb_ratio"] = -0.5
    results = run_fundamentals_checks(df, expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "fundamentals_pe_pb_non_negative")
    assert r.passed is False
    assert "pb_ratio < 0" in r.details


def test_fundamentals_coverage_pass(valid_fundamentals_df: pd.DataFrame):
    results = run_fundamentals_checks(valid_fundamentals_df, expected_symbols=["RELIANCE", "TCS"])
    r = _get_result(results, "fundamentals_symbol_coverage")
    assert r.passed is True


def test_fundamentals_coverage_fail(valid_fundamentals_df: pd.DataFrame):
    expected = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"]
    results = run_fundamentals_checks(valid_fundamentals_df, expected_symbols=expected)
    r = _get_result(results, "fundamentals_symbol_coverage")
    assert r.passed is False


# ---------------------------------------------------------------------------
# News Checks: Passing and Failing Cases
# ---------------------------------------------------------------------------

def test_news_min_articles_pass(valid_news_articles: list[dict]):
    results = run_news_checks(valid_news_articles)
    r = _get_result(results, "news_min_articles")
    assert r.passed is True
    assert "3 article(s)" in r.details


def test_news_min_articles_fail():
    results = run_news_checks([])
    r = _get_result(results, "news_min_articles")
    assert r.passed is False
    assert "0 article(s)" in r.details


def test_news_min_distinct_sources_pass(valid_news_articles: list[dict]):
    results = run_news_checks(valid_news_articles)
    r = _get_result(results, "news_min_distinct_sources")
    assert r.passed is True
    assert "3 distinct source(s)" in r.details


def test_news_min_distinct_sources_fail():
    # Only 2 distinct sources
    articles = [
        {"title": "T1", "url": "https://a.com/1", "published_at": "2026-11-06", "source": "Moneycontrol"},
        {"title": "T2", "url": "https://a.com/2", "published_at": "2026-11-06", "source": "Moneycontrol"},
        {"title": "T3", "url": "https://b.com/3", "published_at": "2026-11-06", "source": "ET Markets"},
    ]
    results = run_news_checks(articles)
    r = _get_result(results, "news_min_distinct_sources")
    assert r.passed is False
    assert "2 distinct source(s)" in r.details


def test_news_required_fields_pass(valid_news_articles: list[dict]):
    # Passing with title/url/published_at/source
    results = run_news_checks(valid_news_articles)
    r = _get_result(results, "news_required_fields_non_null")
    assert r.passed is True


def test_news_required_fields_pass_contract_names():
    # Passing with CONTEXT.md data contract field names: headline & published_ist
    contract_articles = [
        {
            "headline": "Reliance Q2 Results",
            "url": "https://moneycontrol.com/1",
            "published_ist": "2026-11-06 15:30:00",
            "source": "Moneycontrol",
        },
        {
            "headline": "TCS Cloud Contract",
            "url": "https://et.com/2",
            "published_ist": "2026-11-06 15:30:00",
            "source": "ET Markets",
        },
        {
            "headline": "Nifty Market Wrap",
            "url": "https://bs.com/3",
            "published_ist": "2026-11-06 15:30:00",
            "source": "Business Standard",
        },
    ]
    results = run_news_checks(contract_articles)
    r = _get_result(results, "news_required_fields_non_null")
    assert r.passed is True


@pytest.mark.parametrize("missing_field", ["title", "url", "published_at", "source"])
def test_news_required_fields_fail_missing_or_null(valid_news_articles: list[dict], missing_field: str):
    articles = [dict(a) for a in valid_news_articles]
    articles[0][missing_field] = None
    results = run_news_checks(articles)
    r = _get_result(results, "news_required_fields_non_null")
    assert r.passed is False
    assert "missing" in r.details.lower()


# ---------------------------------------------------------------------------
# Architecture Rule: Checks Return Results, raise_if_failed Enforces Boundary
# ---------------------------------------------------------------------------

def test_validators_never_raise_directly_on_bad_data():
    # Validators must return results rather than raising immediately, so callers
    # receive a complete audit log of all failures across the dataset.
    corrupt_df = pd.DataFrame([
        {"symbol": "X", "timestamp": "bad_date", "open": 100.0, "high": 50.0, "low": 200.0, "close": np.nan, "volume": -10}
    ])
    # Calling run_ohlcv_checks should never throw an exception
    results = run_ohlcv_checks(corrupt_df, expected_date="2026-11-06", expected_symbols=["X"])
    assert isinstance(results, list)
    failures = [r for r in results if not r.passed]
    assert len(failures) > 1  # multiple checks failed concurrently


def test_raise_if_failed_passes_when_all_pass():
    passing_results = [
        ValidationResult(name="check1", passed=True, severity="ERROR", details="ok"),
        ValidationResult(name="check2", passed=True, severity="ERROR", details="ok"),
    ]
    # Does not raise
    raise_if_failed(passing_results)


def test_raise_if_failed_raises_data_quality_error():
    results = [
        ValidationResult(name="check1", passed=True, severity="ERROR", details="ok"),
        ValidationResult(name="check2", passed=False, severity="ERROR", details="corrupt rows"),
    ]
    with pytest.raises(DataQualityError) as exc_info:
        raise_if_failed(results)

    err = exc_info.value
    assert len(err.failures) == 1
    assert err.failures[0].name == "check2"
    assert "check2" in str(err)

