"""
src/alerts package.

Provides notification delivery across Telegram, Email, and Console channels
for the StockX data pipeline, adhering to the invariant that notifications
must never crash the calling workflow.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.alerts.notifier import format_validation_failures, notify

def __getattr__(name: str):
    import src.alerts.notifier as _notifier
    if hasattr(_notifier, name):
        return getattr(_notifier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "notify",
    "format_validation_failures",
]

