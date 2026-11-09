"""
src/quality/validators.py

Data quality validation rules for OHLCV, fundamentals, and news data.
"""

from dataclasses import dataclass
from typing import Any
import pandas as pd

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """
    Result of an individual data quality check.

    Checks never raise exceptions directly; they return ValidationResult objects.
    This design pattern allows a validator suite to run completely across all data,
    accumulating every failure into an audit log rather than halting on the first error.
    """
    name: str
    passed: bool
    severity: str = "ERROR"
    details: str = ""


class DataQualityError(Exception):
    """
    Raised when one or more data quality validation checks fail.
    Carries the list of failed ValidationResult objects for caller inspection.
    """

    def __init__(self, failures: list[ValidationResult]):
        self.failures = failures
        self.failed_results = failures  # alias for convenience
        summary_lines = [
            f" - [{f.severity}] {f.name}: {f.details}" if f.details else f" - [{f.severity}] {f.name}"
            for f in failures
        ]
        message = (
            f"Data quality validation failed with {len(failures)} failure(s):\n"
            + "\n".join(summary_lines)
        )
        super().__init__(message)


def raise_if_failed(results: list[ValidationResult]) -> None:
    """
    Raise DataQualityError if any ValidationResult in results has passed == False.

    Why return results instead of raising in check functions?
    Separating validation checks from control flow enables full dataset inspection,
    logging all anomalies at once. Callers explicitly call raise_if_failed() at
    system boundaries to prevent corrupted data from reaching persistent storage.
    """
    failures = [r for r in results if not r.passed]
    if failures:
        raise DataQualityError(failures)


def run_ohlcv_checks(
    df: pd.DataFrame,
    expected_date: str,
    expected_symbols: list[str],
) -> list[ValidationResult]:
    """
    Validate daily OHLCV bars against schema and integrity rules.

    Date comparison compares against expected_date (IST date format YYYY-MM-DD).
    Never calls today() or now(); the date is strictly a parameter.
    """
    results: list[ValidationResult] = []

    # 1. row_count > 0
    if df is None or len(df) == 0:
        results.append(
            ValidationResult(
                name="ohlcv_row_count_positive",
                passed=False,
                severity="ERROR",
                details="DataFrame is empty (0 rows)",
            )
        )
    else:
        results.append(
            ValidationResult(
                name="ohlcv_row_count_positive",
                passed=True,
                severity="ERROR",
                details=f"Found {len(df)} row(s)",
            )
        )

    # 2. no NaN in close
    if df is None or "close" not in df.columns:
        results.append(
            ValidationResult(
                name="ohlcv_no_nan_close",
                passed=False,
                severity="ERROR",
                details="Missing 'close' column in DataFrame",
            )
        )
    else:
        nan_close = int(df["close"].isna().sum())
        results.append(
            ValidationResult(
                name="ohlcv_no_nan_close",
                passed=(nan_close == 0),
                severity="ERROR",
                details="No NaN values in 'close'" if nan_close == 0 else f"Found {nan_close} NaN value(s) in 'close'",
            )
        )

    # 3. all timestamps == expected_date
    if df is None or "timestamp" not in df.columns:
        results.append(
            ValidationResult(
                name="ohlcv_timestamps_match_date",
                passed=False,
                severity="ERROR",
                details="Missing 'timestamp' column in DataFrame",
            )
        )
    elif len(df) == 0:
        results.append(
            ValidationResult(
                name="ohlcv_timestamps_match_date",
                passed=True,
                severity="ERROR",
                details="No rows to validate timestamps",
            )
        )
    else:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if ts.isna().any():
            unparseable = int(ts.isna().sum())
            results.append(
                ValidationResult(
                    name="ohlcv_timestamps_match_date",
                    passed=False,
                    severity="ERROR",
                    details=f"Found {unparseable} unparseable timestamp(s)",
                )
            )
        else:
            if ts.dt.tz is not None:
                ts = ts.dt.tz_convert("Asia/Kolkata")
            date_strs = ts.dt.strftime("%Y-%m-%d")
            mismatches = date_strs[date_strs != expected_date]
            if len(mismatches) > 0:
                sample = list(mismatches.unique()[:3])
                results.append(
                    ValidationResult(
                        name="ohlcv_timestamps_match_date",
                        passed=False,
                        severity="ERROR",
                        details=f"Found {len(mismatches)} timestamp(s) not matching '{expected_date}' (sample: {sample})",
                    )
                )
            else:
                results.append(
                    ValidationResult(
                        name="ohlcv_timestamps_match_date",
                        passed=True,
                        severity="ERROR",
                        details=f"All {len(df)} timestamps match expected date '{expected_date}'",
                    )
                )

    # 4. high >= low
    if df is None or "high" not in df.columns or "low" not in df.columns:
        results.append(
            ValidationResult(
                name="ohlcv_high_gte_low",
                passed=False,
                severity="ERROR",
                details="Missing 'high' or 'low' column",
            )
        )
    else:
        violations = df[(df["high"] < df["low"]) | df["high"].isna() | df["low"].isna()]
        results.append(
            ValidationResult(
                name="ohlcv_high_gte_low",
                passed=(len(violations) == 0),
                severity="ERROR",
                details="All rows satisfy high >= low" if len(violations) == 0 else f"Found {len(violations)} row(s) where high < low",
            )
        )

    # 5. high >= open/close
    if df is None or not {"high", "open", "close"}.issubset(df.columns):
        results.append(
            ValidationResult(
                name="ohlcv_high_gte_open_close",
                passed=False,
                severity="ERROR",
                details="Missing one of 'high', 'open', or 'close' columns",
            )
        )
    else:
        violations = df[
            (df["high"] < df["open"])
            | (df["high"] < df["close"])
            | df["high"].isna()
            | df["open"].isna()
            | df["close"].isna()
        ]
        results.append(
            ValidationResult(
                name="ohlcv_high_gte_open_close",
                passed=(len(violations) == 0),
                severity="ERROR",
                details="All rows satisfy high >= open and high >= close" if len(violations) == 0 else f"Found {len(violations)} row(s) where high < open or high < close",
            )
        )

    # 6. low <= open/close
    if df is None or not {"low", "open", "close"}.issubset(df.columns):
        results.append(
            ValidationResult(
                name="ohlcv_low_lte_open_close",
                passed=False,
                severity="ERROR",
                details="Missing one of 'low', 'open', or 'close' columns",
            )
        )
    else:
        violations = df[
            (df["low"] > df["open"])
            | (df["low"] > df["close"])
            | df["low"].isna()
            | df["open"].isna()
            | df["close"].isna()
        ]
        results.append(
            ValidationResult(
                name="ohlcv_low_lte_open_close",
                passed=(len(violations) == 0),
                severity="ERROR",
                details="All rows satisfy low <= open and low <= close" if len(violations) == 0 else f"Found {len(violations)} row(s) where low > open or low > close",
            )
        )

    # 7. volume >= 0
    if df is None or "volume" not in df.columns:
        results.append(
            ValidationResult(
                name="ohlcv_volume_non_negative",
                passed=False,
                severity="ERROR",
                details="Missing 'volume' column",
            )
        )
    else:
        violations = df[(df["volume"] < 0) | df["volume"].isna()]
        results.append(
            ValidationResult(
                name="ohlcv_volume_non_negative",
                passed=(len(violations) == 0),
                severity="ERROR",
                details="All rows satisfy volume >= 0" if len(violations) == 0 else f"Found {len(violations)} row(s) with volume < 0",
            )
        )

    # 8. no duplicate (symbol, timestamp)
    if df is None or "symbol" not in df.columns or "timestamp" not in df.columns:
        results.append(
            ValidationResult(
                name="ohlcv_no_duplicate_symbol_timestamp",
                passed=False,
                severity="ERROR",
                details="Missing 'symbol' or 'timestamp' column",
            )
        )
    else:
        dups = int(df.duplicated(subset=["symbol", "timestamp"]).sum())
        results.append(
            ValidationResult(
                name="ohlcv_no_duplicate_symbol_timestamp",
                passed=(dups == 0),
                severity="ERROR",
                details="No duplicate (symbol, timestamp) pairs" if dups == 0 else f"Found {dups} duplicate (symbol, timestamp) row(s)",
            )
        )

    # 9. symbol coverage >= settings.MIN_SYMBOL_COVERAGE
    min_cov = getattr(settings, "MIN_SYMBOL_COVERAGE", 0.9)
    if df is None or "symbol" not in df.columns:
        results.append(
            ValidationResult(
                name="ohlcv_symbol_coverage",
                passed=False,
                severity="ERROR",
                details="Missing 'symbol' column",
            )
        )
    elif not expected_symbols:
        results.append(
            ValidationResult(
                name="ohlcv_symbol_coverage",
                passed=True,
                severity="ERROR",
                details="Expected symbols list is empty; 100% coverage",
            )
        )
    else:
        present_symbols = set(df["symbol"].dropna().unique())
        expected_set = set(expected_symbols)
        matched = present_symbols.intersection(expected_set)
        coverage = len(matched) / len(expected_set)
        passed = coverage >= min_cov
        results.append(
            ValidationResult(
                name="ohlcv_symbol_coverage",
                passed=passed,
                severity="ERROR",
                details=(
                    f"Coverage {coverage:.1%} ({len(matched)}/{len(expected_set)} symbols) "
                    f"{'>=' if passed else '<'} threshold {min_cov:.1%}"
                ),
            )
        )

    return results


def run_fundamentals_checks(
    df: pd.DataFrame,
    expected_symbols: list[str],
) -> list[ValidationResult]:
    """
    Validate fundamentals data:
    - market_cap > 0
    - pe/pb null or >= 0
    - coverage ratio >= settings.MIN_SYMBOL_COVERAGE
    """
    results: list[ValidationResult] = []

    # 1. market_cap > 0
    if df is None or len(df) == 0:
        results.append(
            ValidationResult(
                name="fundamentals_market_cap_positive",
                passed=False,
                severity="ERROR",
                details="DataFrame is empty (0 rows)",
            )
        )
    elif "market_cap" not in df.columns:
        results.append(
            ValidationResult(
                name="fundamentals_market_cap_positive",
                passed=False,
                severity="ERROR",
                details="Missing 'market_cap' column",
            )
        )
    else:
        bad_mcap = df[(df["market_cap"].isna()) | (df["market_cap"] <= 0)]
        results.append(
            ValidationResult(
                name="fundamentals_market_cap_positive",
                passed=(len(bad_mcap) == 0),
                severity="ERROR",
                details=f"All {len(df)} rows have market_cap > 0" if len(bad_mcap) == 0 else f"Found {len(bad_mcap)} row(s) with market_cap <= 0 or NaN",
            )
        )

    # 2. pe/pb null or >= 0 (supports pe_ratio/pe, pb_ratio/pb)
    pe_col = next((c for c in ("pe_ratio", "pe") if df is not None and c in df.columns), None)
    pb_col = next((c for c in ("pb_ratio", "pb") if df is not None and c in df.columns), None)

    if df is None or (pe_col is None and pb_col is None):
        results.append(
            ValidationResult(
                name="fundamentals_pe_pb_non_negative",
                passed=False,
                severity="ERROR",
                details="Missing both P/E and P/B columns (expected pe/pe_ratio and pb/pb_ratio)",
            )
        )
    else:
        bad_pe_count = int(df[df[pe_col].notna() & (df[pe_col] < 0)].shape[0]) if pe_col else 0
        bad_pb_count = int(df[df[pb_col].notna() & (df[pb_col] < 0)].shape[0]) if pb_col else 0
        passed = (bad_pe_count == 0) and (bad_pb_count == 0)

        details_parts = []
        if bad_pe_count > 0:
            details_parts.append(f"{bad_pe_count} row(s) with {pe_col} < 0")
        if bad_pb_count > 0:
            details_parts.append(f"{bad_pb_count} row(s) with {pb_col} < 0")

        results.append(
            ValidationResult(
                name="fundamentals_pe_pb_non_negative",
                passed=passed,
                severity="ERROR",
                details="All P/E and P/B values are null or >= 0" if passed else f"Found invalid negative values: {', '.join(details_parts)}",
            )
        )

    # 3. coverage ratio >= settings.MIN_SYMBOL_COVERAGE
    min_cov = getattr(settings, "MIN_SYMBOL_COVERAGE", 0.9)
    if df is None or "symbol" not in df.columns:
        results.append(
            ValidationResult(
                name="fundamentals_symbol_coverage",
                passed=False,
                severity="ERROR",
                details="Missing 'symbol' column",
            )
        )
    elif not expected_symbols:
        results.append(
            ValidationResult(
                name="fundamentals_symbol_coverage",
                passed=True,
                severity="ERROR",
                details="Expected symbols list is empty; 100% coverage",
            )
        )
    else:
        present_symbols = set(df["symbol"].dropna().unique())
        expected_set = set(expected_symbols)
        matched = present_symbols.intersection(expected_set)
        coverage = len(matched) / len(expected_set)
        passed = coverage >= min_cov
        results.append(
            ValidationResult(
                name="fundamentals_symbol_coverage",
                passed=passed,
                severity="ERROR",
                details=(
                    f"Coverage {coverage:.1%} ({len(matched)}/{len(expected_set)} symbols) "
                    f"{'>=' if passed else '<'} threshold {min_cov:.1%}"
                ),
            )
        )

    return results


def run_news_checks(articles: list[dict[str, Any]]) -> list[ValidationResult]:
    """
    Validate news articles before storing in MongoDB:
    - >= 1 article
    - >= 3 distinct sources
    - title/url/published_at/source non-null
      (supports headline/published_ist per CONTEXT.md data contract as well as title/published_at)
    """
    results: list[ValidationResult] = []

    # 1. >= 1 article
    article_count = len(articles) if articles is not None else 0
    results.append(
        ValidationResult(
            name="news_min_articles",
            passed=(article_count >= 1),
            severity="ERROR",
            details=f"Found {article_count} article(s) (threshold: >= 1)",
        )
    )

    # 2. >= 3 distinct sources
    sources = set()
    if articles:
        for a in articles:
            src = a.get("source")
            if src is not None and str(src).strip():
                sources.add(str(src).strip())

    results.append(
        ValidationResult(
            name="news_min_distinct_sources",
            passed=(len(sources) >= 3),
            severity="ERROR",
            details=f"Found {len(sources)} distinct source(s): {sorted(sources)} (threshold: >= 3)",
        )
    )

    # 3. title/url/published_at/source non-null
    if not articles:
        results.append(
            ValidationResult(
                name="news_required_fields_non_null",
                passed=False,
                severity="ERROR",
                details="No articles present to validate required fields",
            )
        )
    else:
        violations: list[str] = []
        for idx, article in enumerate(articles):
            title = article.get("headline") if "headline" in article else article.get("title")
            published = article.get("published_ist") if "published_ist" in article else article.get("published_at")
            url = article.get("url")
            source = article.get("source")

            missing: list[str] = []
            for field_name, val in (
                ("title/headline", title),
                ("url", url),
                ("published_at/published_ist", published),
                ("source", source),
            ):
                if val is None:
                    missing.append(field_name)
                elif isinstance(val, float) and pd.isna(val):
                    missing.append(field_name)
                elif isinstance(val, str) and not val.strip():
                    missing.append(field_name)

            if missing:
                violations.append(f"article[{idx}] missing {','.join(missing)}")

        results.append(
            ValidationResult(
                name="news_required_fields_non_null",
                passed=(len(violations) == 0),
                severity="ERROR",
                details=(
                    f"All {len(articles)} article(s) have non-null required fields"
                    if len(violations) == 0
                    else f"Found {len(violations)} article(s) with missing fields: {'; '.join(violations[:3])}"
                ),
            )
        )

    return results


if __name__ == "__main__":
    import numpy as np

    print("=" * 65)
    print("StockX Data Quality Validator - Sample Run")
    print("=" * 65)

    # Built-in bad sample: one NaN close, one high < low
    bad_sample_df = pd.DataFrame([
        {
            "symbol": "RELIANCE",
            "timestamp": "2026-11-06",
            "open": 2500.0,
            "high": 2550.0,
            "low": 2480.0,
            "close": np.nan,  # Failure: NaN in close
            "volume": 100000,
        },
        {
            "symbol": "TCS",
            "timestamp": "2026-11-06",
            "open": 3500.0,
            "high": 3400.0,   # Failure: high < low (3400 < 3600)
            "low": 3600.0,
            "close": 3450.0,
            "volume": 50000,
        },
    ])

    print("\nRunning OHLCV checks on bad sample...")
    results = run_ohlcv_checks(
        df=bad_sample_df,
        expected_date="2026-11-06",
        expected_symbols=["RELIANCE", "TCS"],
    )

    print(f"\nResults ({len(results)} checks total):")
    for r in results:
        status = "PASSED" if r.passed else "FAILED"
        print(f"[{status:^6}] {r.name:<36} | {r.details}")

    failures = [r for r in results if not r.passed]
    print(f"\nTotal Failures: {len(failures)}")

    try:
        raise_if_failed(results)
    except DataQualityError as exc:
        print(f"\nCaught expected DataQualityError:\n{exc}")

