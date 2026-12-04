"""
src/nlp/eval_sample.py

Sample 50 scored news articles from MongoDB for blind human sentiment labelling.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from pathlib import Path
import random
from typing import Any

from pymongo.collection import Collection

from config.settings import DATA_DIR
from src.database import mongo_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SAMPLE_SIZE = 50
DEFAULT_RANDOM_STATE = 42
DEFAULT_OUTPUT_PATH = DATA_DIR / "labels" / "sentiment_eval_50.csv"
CSV_COLUMNS = ["url", "headline", "source", "ticker", "label"]


def normalize_headline(text: str | None) -> str:
    """Normalize a headline for deduplication (trim, lowercase, collapse whitespace)."""
    if text is None:
        return ""
    return " ".join(str(text).strip().lower().split())


def _format_tickers(raw_tickers: Any) -> str:
    """Format ticker or tickers array into a comma-separated string."""
    if raw_tickers is None:
        return ""
    if isinstance(raw_tickers, (list, tuple, set)):
        parts = [str(item).strip() for item in raw_tickers if str(item).strip()]
        return ", ".join(parts)
    return str(raw_tickers).strip()


def sample_eval_articles(
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    n: int = DEFAULT_SAMPLE_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    force: bool = False,
    collection: Collection | None = None,
) -> dict[str, Any]:
    """
    Sample up to `n` deduplicated articles having both VADER and FinBERT scores,
    and write a blind-labelling CSV (with blank `label` and no model scores).
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")

    out_path = Path(output_path)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file {out_path}; pass --force to overwrite."
        )

    coll = collection if collection is not None else mongo_store.get_collection()
    # Project only metadata needed for blind labelling; never fetch sentiment scores.
    cursor = coll.find(
        {
            "sentiment.vader": {"$exists": True},
            "sentiment.finbert": {"$exists": True},
        },
        {
            "_id": 0,
            "url": 1,
            "headline": 1,
            "title": 1,
            "source": 1,
            "ticker": 1,
            "tickers": 1,
        },
    )

    candidates_raw: list[dict[str, str]] = []
    for doc in cursor:
        url = str(doc.get("url") or "").strip()
        headline = str(doc.get("headline") or doc.get("title") or "").strip()
        if not url or not headline:
            continue
        raw_tickers = doc.get("ticker") if doc.get("ticker") is not None else doc.get("tickers")
        candidates_raw.append(
            {
                "url": url,
                "headline": headline,
                "source": str(doc.get("source") or "").strip(),
                "ticker": _format_tickers(raw_tickers),
                "label": "",
            }
        )

    # Sort before deduplicating and sampling so random_state is reproducible
    # regardless of MongoDB scan order.
    candidates_raw.sort(key=lambda row: row["url"])

    seen_headlines: set[str] = set()
    deduped: list[dict[str, str]] = []
    for row in candidates_raw:
        norm = normalize_headline(row["headline"])
        if norm in seen_headlines:
            continue
        seen_headlines.add(norm)
        deduped.append(row)

    if not deduped:
        raise ValueError(
            "No eligible articles found with both sentiment.vader and sentiment.finbert."
        )

    sample_count = min(n, len(deduped))
    if sample_count < n:
        logger.warning(
            "Only %d deduplicated articles available (requested %d); sampling all %d",
            len(deduped),
            n,
            sample_count,
        )

    rng = random.Random(random_state)
    sampled = rng.sample(deduped, sample_count)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(sampled)

    logger.info(
        "Wrote %d blind eval rows (from %d raw, %d deduplicated, seed=%d) to %s",
        sample_count,
        len(candidates_raw),
        len(deduped),
        random_state,
        out_path,
    )
    return {
        "output_path": str(out_path),
        "eligible_raw": len(candidates_raw),
        "eligible_deduped": len(deduped),
        "sampled": sample_count,
        "random_state": random_state,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for eval_sample."""
    parser = argparse.ArgumentParser(
        description="Sample 50 dual-scored news articles into a blind-labelling CSV."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Number of articles to sample (default: {DEFAULT_SAMPLE_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random seed (default: {DEFAULT_RANDOM_STATE}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite output CSV if it already exists.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for creating the blind evaluation CSV."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return sample_eval_articles(
        output_path=args.output,
        n=args.n,
        random_state=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    summary = main()
    print(
        f"Saved {summary['sampled']} blind evaluation articles to {summary['output_path']} "
        f"(deduplicated pool: {summary['eligible_deduped']}, seed={summary['random_state']})."
    )
