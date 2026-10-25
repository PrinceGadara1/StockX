"""
src/data_ingestion/news_scraper.py

Step 1.2, part 2: a NewsScraper class that parses RSS feeds from multiple
financial news sources, extracts structured fields from each article, maps
mentioned companies to NSE tickers, deduplicates articles that appear
across multiple sources, and normalizes every timestamp to IST.

Run directly:
    python -m src.data_ingestion.news_scraper
"""

import time
import hashlib
from datetime import datetime
from typing import Optional

import feedparser
import pytz

from config.settings import (
    RSS_FEEDS,
    NEWS_RETRY_ATTEMPTS,
    NEWS_RETRY_BASE_DELAY_SECONDS,
)
from src.data_ingestion.ticker_matcher import extract_tickers
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST = pytz.timezone("Asia/Kolkata")


class NewsScraper:
    """
    Fetches and parses RSS feeds from financial news sources, returning a
    clean, deduplicated list of article dicts.

    Each article dict has the shape:
        {
            "headline": str,
            "summary": str,
            "published_ist": datetime (timezone-aware, IST),
            "source": str,
            "source_url": str,
            "tickers_mentioned": list[str],
        }
    """

    def __init__(self, feeds: list[dict] = None,
                 retry_attempts: int = NEWS_RETRY_ATTEMPTS,
                 retry_base_delay: int = NEWS_RETRY_BASE_DELAY_SECONDS):
        self.feeds = feeds or RSS_FEEDS
        self.retry_attempts = retry_attempts
        self.retry_base_delay = retry_base_delay

    def fetch_feed(self, feed_url: str, source_name: str) -> list[dict]:
        """
        Fetch and parse a single RSS feed, with exponential backoff
        retries — per the roadmap's explicit guidance: "retry after 1s,
        then 2s, then 4s, then 8s."
        """
        for attempt in range(1, self.retry_attempts + 1):
            try:
                logger.info(f"Fetching RSS feed: {source_name} "
                            f"(attempt {attempt}/{self.retry_attempts})")
                parsed = feedparser.parse(feed_url)

                # feedparser doesn't raise on HTTP errors — it just hands
                # back an empty/partial feed and sets `.bozo` (1 = parse
                # error occurred) plus `.status` for the HTTP code. We
                # check both explicitly rather than trusting an empty
                # `entries` list to mean "no news today."
                if parsed.bozo and not parsed.entries:
                    raise ValueError(f"Feed parse error: {parsed.get('bozo_exception')}")

                status = getattr(parsed, "status", 200)
                if status == 429:
                    raise ValueError("Rate limited (HTTP 429)")
                if status >= 400:
                    raise ValueError(f"HTTP {status}")

                articles = [
                    self._parse_entry(entry, source_name)
                    for entry in parsed.entries
                ]
                logger.info(f"{source_name}: parsed {len(articles)} articles")
                return articles

            except Exception as exc:
                logger.warning(f"{source_name}: attempt {attempt} failed — {exc}")
                if attempt < self.retry_attempts:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))  # 1, 2, 4, 8...
                    time.sleep(delay)

        logger.error(f"{source_name}: all {self.retry_attempts} attempts failed. Skipping feed.")
        return []

    def _parse_entry(self, entry, source_name: str) -> dict:
        """Extract and normalize the fields we care about from one
        feedparser entry."""
        headline = getattr(entry, "title", "").strip()
        summary = getattr(entry, "summary", "").strip()
        source_url = getattr(entry, "link", "")
        published_ist = self._normalize_timestamp(entry)

        combined_text = f"{headline} {summary}"
        tickers = extract_tickers(combined_text)

        return {
            "headline": headline,
            "summary": summary,
            "published_ist": published_ist,
            "source": source_name,
            "source_url": source_url,
            "tickers_mentioned": tickers,
        }

    @staticmethod
    def _normalize_timestamp(entry) -> Optional[datetime]:
        """
        RSS timestamps arrive in inconsistent formats across sources —
        the roadmap explicitly flags this. feedparser already does the
        hard work of parsing varied RSS date formats into a
        `published_parsed` time.struct_time (always in UTC), so our job
        is just the timezone conversion: UTC -> IST.
        """
        time_struct = getattr(entry, "published_parsed", None)
        if time_struct is None:
            return None

        utc_dt = datetime(*time_struct[:6], tzinfo=pytz.UTC)
        return utc_dt.astimezone(IST)

    def fetch_all(self) -> list[dict]:
        """Fetch every configured feed and return a single deduplicated list."""
        all_articles = []
        for feed in self.feeds:
            articles = self.fetch_feed(feed["url"], feed["source"])
            all_articles.extend(articles)
            time.sleep(1)  # be polite between feeds, same reasoning as in stock_fetcher

        deduped = self.deduplicate(all_articles)
        logger.info(f"Fetched {len(all_articles)} total articles, "
                     f"{len(deduped)} after deduplication "
                     f"({len(all_articles) - len(deduped)} duplicates removed)")
        return deduped

    @staticmethod
    def deduplicate(articles: list[dict]) -> list[dict]:
        """
        Remove articles that are the same underlying story republished by
        multiple sources. We can't rely on exact headline string equality
        — sources often add their own prefix/suffix or punctuation — so
        we normalize each headline before comparing: lowercase, strip
        whitespace, and collapse it to a hash. This catches "Reliance Q3
        results beat estimates" and "Reliance Q3 results beat estimates "
        (trailing space) as duplicates, but will NOT catch genuinely
        differently-worded coverage of the same event — that's a much
        harder NLP problem (similarity scoring) that's out of scope here.
        """
        seen_hashes = set()
        deduped = []

        for article in articles:
            normalized = article["headline"].strip().lower()
            article_hash = hashlib.md5(normalized.encode("utf-8")).hexdigest()

            if article_hash not in seen_hashes:
                seen_hashes.add(article_hash)
                deduped.append(article)

        return deduped


if __name__ == "__main__":
    scraper = NewsScraper()
    articles = scraper.fetch_all()
    for article in articles[:5]:
        print(f"[{article['source']}] {article['headline']}")
        print(f"  Tickers: {article['tickers_mentioned']}")
        print(f"  Published (IST): {article['published_ist']}")
        print()
