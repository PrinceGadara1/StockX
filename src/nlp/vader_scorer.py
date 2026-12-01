"""
src/nlp/vader_scorer.py

VADER sentiment baseline scorer for news headlines stored in MongoDB.
"""

from __future__ import annotations

import argparse
from typing import Any

from pymongo.collection import Collection
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.database import mongo_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

_analyzer: SentimentIntensityAnalyzer | None = None


def _get_analyzer() -> SentimentIntensityAnalyzer:
    """Return the lazily created singleton SentimentIntensityAnalyzer."""
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
        logger.info("Initialized VADER SentimentIntensityAnalyzer singleton")
    return _analyzer


def score_headline(text: str) -> dict[str, float]:
    """
    Score a single headline with VADER.

    Returns:
        Dict with keys: compound, pos, neu, neg.
    """
    clean_text = "" if text is None else str(text)
    raw = _get_analyzer().polarity_scores(clean_text)
    return {
        "compound": float(raw["compound"]),
        "pos": float(raw["pos"]),
        "neu": float(raw["neu"]),
        "neg": float(raw["neg"]),
    }


def score_headlines(texts: list[str]) -> list[dict[str, float]]:
    """Score a list of headlines with VADER, preserving input order."""
    return [score_headline(text) for text in texts]


def score_unscored_articles(
    limit: int = 200,
    collection: Collection | None = None,
) -> dict[str, Any]:
    """
    Normalize null sentiment objects, fetch unscored articles, score headlines
    with VADER, and persist results to MongoDB.
    """
    normalized = mongo_store.ensure_sentiment_objects(collection=collection)
    articles = mongo_store.get_unscored("vader", limit=limit, collection=collection)
    if not articles:
        logger.info("No unscored articles found for model='vader'")
        return {"normalized": normalized, "found": 0, "scored": 0, "samples": []}

    scores = score_headlines([article["headline"] for article in articles])
    scores_by_url = {
        article["url"]: score for article, score in zip(articles, scores)
    }
    scored = mongo_store.set_sentiment_batch(
        "vader", scores_by_url, collection=collection
    )
    samples = [
        (article["headline"], score["compound"])
        for article, score in list(zip(articles, scores))[:5]
    ]
    logger.info(
        "VADER scoring complete: normalized=%d found=%d scored=%d",
        normalized,
        len(articles),
        scored,
    )
    return {
        "normalized": normalized,
        "found": len(articles),
        "scored": scored,
        "samples": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score unscored Mongo news with VADER.")
    parser.add_argument("--limit", type=int, default=200, help="Max articles to score.")
    args = parser.parse_args()

    summary = score_unscored_articles(limit=args.limit)
    print(f"Normalized null sentiment docs: {summary['normalized']}")
    print(f"Unscored articles found       : {summary['found']}")
    print(f"Articles scored (vader)       : {summary['scored']}")
    print("Sample (headline, compound):")
    for headline, compound in summary["samples"]:
        print(f"  [{compound:+.4f}] {headline}")
