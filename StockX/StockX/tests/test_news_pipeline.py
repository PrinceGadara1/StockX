"""
tests/test_news_pipeline.py

Sanity checks for ticker_matcher.py and news_scraper.py's pure-logic
pieces (dedup, timestamp normalization) using synthetic data — no
network access or live RSS feeds required.

Run directly:
    python -m tests.test_news_pipeline
"""

from datetime import datetime, timezone

from src.data_ingestion.ticker_matcher import extract_tickers
from src.data_ingestion.news_scraper import NewsScraper


# ---------------------------------------------------------------------------
# ticker_matcher tests
# ---------------------------------------------------------------------------

def test_single_company_match():
    result = extract_tickers("Reliance Industries posted record profits this quarter.")
    assert result == ["RELIANCE"], f"expected ['RELIANCE'], got {result}"
    print("test_single_company_match: PASS")


def test_multiple_company_match():
    result = extract_tickers("TCS and Infosys both announced share buybacks.")
    assert result == ["INFY", "TCS"], f"expected sorted ['INFY', 'TCS'], got {result}"
    print("test_multiple_company_match: PASS")


def test_no_false_positive_substring_match():
    """'switch' contains the substring 'itc', but should NOT match ITC
    the company — this is exactly the disambiguation problem the
    roadmap calls out."""
    result = extract_tickers("The company plans to switch its energy supplier.")
    assert result == [], f"expected no matches, got {result}"
    print("test_no_false_positive_substring_match: PASS")


def test_case_insensitive_match():
    result = extract_tickers("MARUTI SUZUKI reported strong sales.")
    assert result == ["MARUTI"], f"expected ['MARUTI'], got {result}"
    print("test_case_insensitive_match: PASS")


def test_no_match_returns_empty_list():
    result = extract_tickers("The weather today is sunny with a light breeze.")
    assert result == []
    print("test_no_match_returns_empty_list: PASS")


def test_empty_string_does_not_crash():
    result = extract_tickers("")
    assert result == []
    print("test_empty_string_does_not_crash: PASS")


# ---------------------------------------------------------------------------
# NewsScraper.deduplicate() tests — pure function, no network needed
# ---------------------------------------------------------------------------

def _make_article(headline: str, source: str = "TestSource") -> dict:
    return {
        "headline": headline,
        "summary": "",
        "published_ist": datetime.now(timezone.utc),
        "source": source,
        "source_url": "https://example.com",
        "tickers_mentioned": [],
    }


def test_deduplicate_removes_exact_duplicate_headlines():
    articles = [
        _make_article("Reliance Q3 results beat estimates", source="Moneycontrol"),
        _make_article("Reliance Q3 results beat estimates", source="ET Markets"),
    ]
    result = NewsScraper.deduplicate(articles)
    assert len(result) == 1, f"expected 1 article after dedup, got {len(result)}"
    print("test_deduplicate_removes_exact_duplicate_headlines: PASS")


def test_deduplicate_is_case_and_whitespace_insensitive():
    articles = [
        _make_article("  Reliance Q3 results beat estimates  "),
        _make_article("RELIANCE Q3 RESULTS BEAT ESTIMATES"),
    ]
    result = NewsScraper.deduplicate(articles)
    assert len(result) == 1, f"expected 1 article after dedup, got {len(result)}"
    print("test_deduplicate_is_case_and_whitespace_insensitive: PASS")


def test_deduplicate_keeps_genuinely_different_headlines():
    articles = [
        _make_article("Reliance Q3 results beat estimates"),
        _make_article("TCS announces share buyback program"),
    ]
    result = NewsScraper.deduplicate(articles)
    assert len(result) == 2, f"expected 2 distinct articles, got {len(result)}"
    print("test_deduplicate_keeps_genuinely_different_headlines: PASS")


def test_deduplicate_handles_empty_list():
    assert NewsScraper.deduplicate([]) == []
    print("test_deduplicate_handles_empty_list: PASS")


def run_all_tests():
    test_fns = [
        test_single_company_match,
        test_multiple_company_match,
        test_no_false_positive_substring_match,
        test_case_insensitive_match,
        test_no_match_returns_empty_list,
        test_empty_string_does_not_crash,
        test_deduplicate_removes_exact_duplicate_headlines,
        test_deduplicate_is_case_and_whitespace_insensitive,
        test_deduplicate_keeps_genuinely_different_headlines,
        test_deduplicate_handles_empty_list,
    ]
    print(f"Running {len(test_fns)} tests...\n")
    for fn in test_fns:
        fn()
    print("\nAll tests passed.")


if __name__ == "__main__":
    run_all_tests()
