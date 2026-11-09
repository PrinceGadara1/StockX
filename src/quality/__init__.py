"""
src/quality package.

Provides data quality validation checks for OHLCV, fundamentals, and news data
before storage into the primary data stores (TimescaleDB, MongoDB).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.quality.validators import (
        DataQualityError,
        ValidationResult,
        raise_if_failed,
        run_fundamentals_checks,
        run_news_checks,
        run_ohlcv_checks,
    )

def __getattr__(name: str):
    import src.quality.validators as _validators
    if hasattr(_validators, name):
        return getattr(_validators, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "ValidationResult",
    "DataQualityError",
    "raise_if_failed",
    "run_ohlcv_checks",
    "run_fundamentals_checks",
    "run_news_checks",
]
