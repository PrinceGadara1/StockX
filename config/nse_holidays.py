"""
config/nse_holidays.py

Official NSE trading holidays.  This list is intentionally LEFT EMPTY.
Fill it from NSE's official calendar before running the pipeline in
production — never invent or guess dates.

Source: https://www.nseindia.com/products-services/equity-market-holidays

Format: ISO 8601 date strings, one per line, e.g.:
    "2024-01-26",   # Republic Day

TODO: populate from NSE's official holiday calendar before going live.
"""

NSE_HOLIDAYS: frozenset[str] = frozenset(
    {
        # TODO: add official NSE holiday dates here (YYYY-MM-DD strings).
        # Example (do NOT uncomment without verifying against NSE calendar):
        # "2024-01-26",  # Republic Day
        # "2024-03-25",  # Holi
    }
)

