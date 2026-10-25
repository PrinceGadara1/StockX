"""
src/data_ingestion/ticker_matcher.py

Step 1.2 stretch goal: scan free-text news content and identify which
NSE-listed companies are mentioned, mapping company names (as they
actually appear in news prose) to their ticker symbols.

This is harder than it looks. Naive substring matching ("does the text
contain 'TCS'?") produces false positives constantly — "TCS" can appear
in non-stock contexts (e.g. as an unrelated acronym), and "ITC" is a
3-letter word that could coincidentally appear elsewhere. The roadmap
explicitly calls this out under "Ticker disambiguation."

Run directly (demo against sample text):
    python -m src.data_ingestion.ticker_matcher
"""

import re

from config.settings import COMPANY_NAME_TO_TICKER
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _build_pattern() -> re.Pattern:
    """
    Build one compiled regex that matches any known company name variant,
    as a whole word/phrase (not a substring of some unrelated word).

    Sorting by length (longest first) matters: if "reliance" and
    "reliance industries" are both in the whitelist, we want the regex
    engine to have the chance to match the longer, more specific phrase.
    re.escape() is essential here because company names can contain
    regex-special characters (e.g. "L&T" — '&' isn't special, but this is
    a defensive habit you want for any user-supplied or data-driven text
    that gets dropped into a pattern).
    """
    names = sorted(COMPANY_NAME_TO_TICKER.keys(), key=len, reverse=True)
    escaped = [re.escape(name) for name in names]  ##If your company names ever contain regex-special characters, they could change the meaning of the pattern.
                                                   ##re.escape() automatically escapes them so they're treated as normal text.
      
    # \b...\b enforces word boundaries, so "itc" inside "switch" never
    # matches — "itc" must appear as its own standalone word/phrase.
    pattern_str = r"\b(" + "|".join(escaped) + r")\b"
    return re.compile(pattern_str, flags=re.IGNORECASE)


_TICKER_PATTERN = _build_pattern()


def extract_tickers(text: str) -> list[str]:
    """
    Scan `text` and return the sorted, de-duplicated list of NSE ticker
    symbols mentioned, based on the COMPANY_NAME_TO_TICKER whitelist.

    Args:
        text: any free text (a news headline, summary, or full article body).

    Returns:
        A sorted list of unique ticker symbols, e.g. ["RELIANCE", "TCS"].
        Empty list if nothing in the whitelist was mentioned.
    """
    if not text:
        return []

    matches = _TICKER_PATTERN.findall(text)
    # findall() returns the matched company-name TEXT (e.g. "Reliance
    # Industries"), not the ticker — we still need to look up each match
    # in the whitelist. .lower() because the whitelist keys are lowercase
    # but the matched text preserves whatever casing appeared in the article.
    tickers = {COMPANY_NAME_TO_TICKER[match.lower()] for match in matches}
    return sorted(tickers)


if __name__ == "__main__":
    samples = [
        "Reliance Industries posted strong Q3 results, beating estimates.",
        "TCS and Infosys both announced buybacks this week.",
        "The switch to renewable energy benefits ITC's hotel division.",  # 'switch' should NOT match
        "Maruti Suzuki sales rose 12% YoY while Tata Motors saw a decline.",
    ]
    for text in samples:
        print(f"{text!r}\n  -> {extract_tickers(text)}\n")
