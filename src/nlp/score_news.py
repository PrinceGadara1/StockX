"""
src/nlp/score_news.py

Bulk sentiment scoring runner for MongoDB news_articles using VADER and/or FinBERT.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import time
from typing import Any, Literal

from pymongo.collection import Collection

from config.settings import NLP_BATCH_SIZE
from src.database import mongo_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

ModelChoice = Literal["vader", "finbert", "both"]
_VALID_MODELS = ("vader", "finbert", "both")


def _resolve_models(model: str) -> list[str]:
    """Validate and expand the model selection into ordered model names."""
    model_key = model.strip().lower()
    if model_key not in _VALID_MODELS:
        raise ValueError(f"Unsupported model {model!r}; expected one of {_VALID_MODELS}")
    if model_key == "both":
        return ["vader", "finbert"]
    return [model_key]


def _fetch_articles(
    model_name: str,
    limit: int | None,
    rescore: bool,
    collection: Collection,
) -> list[dict[str, Any]]:
    """Fetch candidate articles for scoring (unscored via mongo_store, or all on rescore)."""
    if limit is not None and limit == 0:
        return []

    if not rescore:
        if limit is None:
            total_unscored = collection.count_documents(
                {f"sentiment.{model_name}": {"$exists": False}}
            )
            if total_unscored <= 0:
                return []
            fetch_limit = total_unscored
        else:
            fetch_limit = limit
        return mongo_store.get_unscored(
            model_name, limit=fetch_limit, collection=collection
        )

    cursor = collection.find(
        {"url": {"$exists": True, "$ne": ""}},
        {"_id": 0, "url": 1, "headline": 1, "title": 1},
    )
    if limit is not None:
        cursor = cursor.limit(limit)

    articles: list[dict[str, Any]] = []
    for doc in cursor:
        url = doc.get("url")
        if not url:
            continue
        headline = doc.get("headline") or doc.get("title") or ""
        articles.append({"url": url, "headline": headline})
    return articles


def _score_texts(
    model_name: str,
    headlines: list[str],
    batch_size: int,
) -> list[dict[str, Any]]:
    """Dispatch headline scoring to the requested model module."""
    if model_name == "vader":
        from src.nlp import vader_scorer

        return vader_scorer.score_headlines(headlines)
    if model_name == "finbert":
        from src.nlp import finbert_scorer

        return finbert_scorer.score_headlines(headlines, batch_size=batch_size)
    raise ValueError(f"Unknown model {model_name!r}")


def _score_model(
    model_name: str,
    limit: int | None,
    batch_size: int,
    rescore: bool,
    collection: Collection,
) -> dict[str, Any]:
    """Score articles in chunks for a single model with chunk-level error isolation."""
    articles = _fetch_articles(
        model_name, limit=limit, rescore=rescore, collection=collection
    )
    total = len(articles)
    if total == 0:
        logger.info("[%s] 0 articles to score (rescore=%s)", model_name, rescore)
        return {
            "found": 0,
            "scored": 0,
            "failed": 0,
            "chunks_ok": 0,
            "chunks_failed": 0,
            "elapsed_seconds": 0.0,
        }

    chunks = [articles[i : i + batch_size] for i in range(0, total, batch_size)]
    total_chunks = len(chunks)
    done = 0
    scored = 0
    failed = 0
    chunks_ok = 0
    chunks_failed = 0
    t0 = time.perf_counter()

    for chunk_idx, chunk in enumerate(chunks, start=1):
        try:
            headlines = [article["headline"] for article in chunk]
            scores = _score_texts(model_name, headlines, batch_size=batch_size)
            if len(scores) != len(chunk):
                raise ValueError(
                    f"Scorer '{model_name}' returned {len(scores)} scores for {len(chunk)} articles"
                )
            scores_by_url = {
                article["url"]: score for article, score in zip(chunk, scores)
            }
            updated = mongo_store.set_sentiment_batch(
                model_name, scores_by_url, collection=collection
            )
            scored += updated
            chunks_ok += 1
        except Exception:
            failed += len(chunk)
            chunks_failed += 1
            logger.exception(
                "[%s] chunk %d/%d failed (%d articles); skipping",
                model_name,
                chunk_idx,
                total_chunks,
                len(chunk),
            )
        finally:
            done += len(chunk)
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            logger.info(
                "[%s] chunk %d/%d: %d/%d done (elapsed=%.2fs, %.1f headlines/sec)",
                model_name,
                chunk_idx,
                total_chunks,
                done,
                total,
                elapsed,
                rate,
            )

    model_elapsed = time.perf_counter() - t0
    model_rate = done / model_elapsed if model_elapsed > 0 else 0.0
    logger.info(
        "[%s] summary: found=%d scored=%d failed=%d chunks_ok=%d chunks_failed=%d elapsed=%.2fs (%.1f headlines/sec)",
        model_name,
        total,
        scored,
        failed,
        chunks_ok,
        chunks_failed,
        model_elapsed,
        model_rate,
    )
    return {
        "found": total,
        "scored": scored,
        "failed": failed,
        "chunks_ok": chunks_ok,
        "chunks_failed": chunks_failed,
        "elapsed_seconds": round(model_elapsed, 4),
    }


def score_unscored(
    model: ModelChoice = "both",
    limit: int | None = None,
    batch_size: int = NLP_BATCH_SIZE,
    rescore: bool = False,
    collection: Collection | None = None,
) -> dict[str, Any]:
    """
    Score unscored (or all when rescore=True) MongoDB news articles in chunks.

    Args:
        model: Which scorer(s) to run ("vader", "finbert", or "both").
        limit: Max articles per model to process, or None for all matching articles.
        batch_size: Chunk size (and inference batch size for FinBERT).
        rescore: If True, re-score existing articles and overwrite sentiment.<model>.
        collection: Optional pymongo/mongomock Collection override.

    Returns:
        Summary dictionary with normalized count, totals, and per-model counts.
    """
    models = _resolve_models(model)
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative or None")

    coll = collection if collection is not None else mongo_store.get_collection()
    normalized = mongo_store.ensure_sentiment_objects(collection=coll)

    overall_start = time.perf_counter()
    per_model: dict[str, dict[str, Any]] = {}
    for model_name in models:
        per_model[model_name] = _score_model(
            model_name=model_name,
            limit=limit,
            batch_size=batch_size,
            rescore=rescore,
            collection=coll,
        )

    total_elapsed = time.perf_counter() - overall_start
    total_found = sum(stats["found"] for stats in per_model.values())
    total_scored = sum(stats["scored"] for stats in per_model.values())
    total_failed = sum(stats["failed"] for stats in per_model.values())
    total_chunks_ok = sum(stats["chunks_ok"] for stats in per_model.values())
    total_chunks_failed = sum(stats["chunks_failed"] for stats in per_model.values())

    logger.info(
        "score_unscored complete: model=%s rescore=%s normalized=%d found=%d scored=%d failed=%d chunks_ok=%d chunks_failed=%d elapsed=%.2fs",
        model.strip().lower(),
        rescore,
        normalized,
        total_found,
        total_scored,
        total_failed,
        total_chunks_ok,
        total_chunks_failed,
        total_elapsed,
    )

    summary: dict[str, Any] = {
        "model": model.strip().lower(),
        "rescore": rescore,
        "normalized": normalized,
        "found": total_found,
        "scored": total_scored,
        "failed": total_failed,
        "chunks_ok": total_chunks_ok,
        "chunks_failed": total_chunks_failed,
        "elapsed_seconds": round(total_elapsed, 4),
    }
    summary.update(per_model)
    return summary


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build the CLI argument parser for score-news."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Bulk-score MongoDB news_articles with VADER and/or FinBERT.",
    )
    parser.add_argument(
        "--model",
        choices=_VALID_MODELS,
        default="both",
        help="Model(s) to run (default: both).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum articles per model to score (default: all unscored).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=NLP_BATCH_SIZE,
        help=f"Chunk / inference batch size (default: {NLP_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        default=False,
        help="Re-score already scored articles and overwrite existing sentiment fields.",
    )
    return parser


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> dict[str, Any]:
    """CLI entrypoint for bulk news sentiment scoring."""
    parser = build_parser(prog=prog)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return score_unscored(
        model=args.model,
        limit=args.limit,
        batch_size=args.batch_size,
        rescore=args.rescore,
    )


if __name__ == "__main__":
    result = main()
    print(
        f"score-news complete | model={result['model']} rescore={result['rescore']} "
        f"normalized={result['normalized']} found={result['found']} "
        f"scored={result['scored']} failed={result['failed']} "
        f"elapsed={result['elapsed_seconds']:.2f}s"
    )
