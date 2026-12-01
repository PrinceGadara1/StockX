"""
src/database/mongo_store.py

MongoDB connection management, indexing, and CRUD operations for news articles.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient, UpdateOne
from pymongo.collection import Collection
from pymongo.database import Database

from config.settings import MONGO_DB, MONGO_URI
from src.utils.logger import get_logger

logger = get_logger(__name__)

_client: MongoClient | None = None
COLLECTION_NAME = "news_articles"


def get_client() -> MongoClient:
    """Return the lazily created singleton MongoClient."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI)
        logger.info("Initialized MongoClient singleton connected to %s", MONGO_URI)
    return _client


def get_db(db_name: str | None = None) -> Database:
    """Return the database instance from settings (singleton client)."""
    client = get_client()
    return client[db_name or MONGO_DB]


def get_collection(collection_name: str = COLLECTION_NAME) -> Collection:
    """Return a collection from the default database."""
    return get_db()[collection_name]


def ensure_indexes(collection: Collection | None = None) -> list[str]:
    """
    Ensure required indexes exist on the news_articles collection:
    - Unique index on url (deduplication)
    - Index on published_at (DESC)
    - Multikey index on tickers
    - Compound index on (tickers ASC, published_at DESC)

    Idempotent: MongoDB no-ops if identical indexes already exist.
    """
    if collection is None:
        collection = get_collection()

    indexes = [
        collection.create_index([("url", ASCENDING)], unique=True, name="uq_news_articles_url"),
        collection.create_index([("published_at", DESCENDING)], name="ix_news_articles_published_at_desc"),
        collection.create_index([("tickers", ASCENDING)], name="ix_news_articles_tickers"),
        collection.create_index(
            [("tickers", ASCENDING), ("published_at", DESCENDING)],
            name="ix_news_articles_tickers_published_at",
        ),
    ]
    logger.info("Ensured indexes on '%s': %s", collection.name, indexes)
    return indexes


def _normalize_datetime(dt_val: Any) -> datetime:
    """Normalize datetime or date-like object to UTC datetime."""
    if isinstance(dt_val, datetime):
        if dt_val.tzinfo is not None:
            return dt_val.astimezone(timezone.utc)
        return dt_val.replace(tzinfo=timezone.utc)
    if isinstance(dt_val, str):
        try:
            from dateutil import parser
            parsed = parser.parse(dt_val)
            if parsed.tzinfo is not None:
                return parsed.astimezone(timezone.utc)
            return parsed.replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return datetime.now(timezone.utc)


def _map_article(raw: dict[str, Any]) -> dict[str, Any] | None:
    """
    Map raw article fields (from scraper or caller) to the standard document shape:
    title, content (full text), url, source, published_at (UTC),
    tickers (list), entities (list), sentiment_score (None for now), ingested_at (UTC).
    """
    url = raw.get("url") or raw.get("source_url")
    if not url:
        return None

    title = raw.get("title") or raw.get("headline") or ""
    content = raw.get("content") or raw.get("summary") or ""
    source = raw.get("source") or ""

    raw_pub = raw.get("published_at") or raw.get("published_ist")
    published_at = _normalize_datetime(raw_pub)

    raw_tickers = raw.get("tickers") or raw.get("tickers_mentioned") or []
    if isinstance(raw_tickers, (list, tuple, set)):
        tickers = [str(t).strip() for t in raw_tickers if t]
    elif isinstance(raw_tickers, str):
        tickers = [raw_tickers.strip()]
    else:
        tickers = []

    raw_entities = raw.get("entities") or []
    if isinstance(raw_entities, (list, tuple, set)):
        entities = list(raw_entities)
    else:
        entities = []

    sentiment_score = raw.get("sentiment_score", None)
    ingested_at = datetime.now(timezone.utc)

    return {
        "title": title,
        "content": content,
        "url": url,
        "source": source,
        "published_at": published_at,
        "tickers": tickers,
        "entities": entities,
        "sentiment_score": sentiment_score,
        "ingested_at": ingested_at,
    }


def insert_articles(
    articles: list[dict[str, Any]],
    collection: Collection | None = None,
) -> int:
    """
    Insert a list of news articles using bulk upserts keyed on 'url'.
    Maps scraper fields to the standard news_articles document shape.
    Re-running never duplicates.

    Args:
        articles: List of article dicts (raw scraper format or formatted).
        collection: Optional pymongo Collection (defaults to news_articles).

    Returns:
        Number of newly inserted/upserted articles.
    """
    if not articles:
        return 0

    if collection is None:
        collection = get_collection()

    ensure_indexes(collection)

    operations: list[UpdateOne] = []
    for raw in articles:
        doc = _map_article(raw)
        if not doc:
            continue

        url = doc["url"]
        set_fields = {k: v for k, v in doc.items() if k not in ("ingested_at", "url")}
        operations.append(
            UpdateOne(
                {"url": url},
                {
                    "$set": set_fields,
                    "$setOnInsert": {
                        "url": url,
                        "ingested_at": doc["ingested_at"],
                    },
                },
                upsert=True,
            )
        )

    if not operations:
        return 0

    result = collection.bulk_write(operations, ordered=False)
    inserted_count = result.upserted_count
    logger.info(
        "Bulk upserted %d new articles (%d modified) out of %d operations",
        inserted_count,
        result.modified_count,
        len(operations),
    )
    return inserted_count


def find_by_ticker(
    ticker: str,
    limit: int = 50,
    since: datetime | None = None,
    collection: Collection | None = None,
) -> list[dict[str, Any]]:
    """
    Find articles mentioning a specific ticker, sorted by published_at desc.

    Args:
        ticker: Stock symbol (e.g. 'RELIANCE' or 'RELIANCE.NS').
        limit: Max number of documents to return.
        since: Filter articles published >= since (UTC).
        collection: Optional pymongo Collection.

    Returns:
        List of matching article documents.
    """
    if collection is None:
        collection = get_collection()

    clean = ticker.strip().upper()
    variants = [clean]
    if clean.endswith(".NS"):
        variants.append(clean[:-3])
    else:
        variants.append(f"{clean}.NS")

    query: dict[str, Any] = {"tickers": {"$in": variants}}

    if since is not None:
        since_dt = _normalize_datetime(since)
        query["published_at"] = {"$gte": since_dt}

    cursor = (
        collection.find(query)
        .sort("published_at", DESCENDING)
        .limit(limit)
    )
    return list(cursor)


def ensure_sentiment_objects(collection: Collection | None = None) -> int:
    """
    Normalize null (or missing) sentiment fields to {} so dotted updates succeed.

    Idempotent: documents that already have a sentiment object are untouched.
    """
    if collection is None:
        collection = get_collection()

    # MongoDB rejects a dotted $set like "sentiment.vader" when the parent field
    # is null, so null parents must be converted to {} first.
    result = collection.update_many(
        {"sentiment": None},
        {"$set": {"sentiment": {}}},
    )
    logger.info("ensure_sentiment_objects: normalized %d articles", result.modified_count)
    return result.modified_count


def get_unscored(
    model: str,
    limit: int = 200,
    collection: Collection | None = None,
) -> list[dict[str, Any]]:
    """
    Return articles missing sentiment.<model>, projecting url and headline.
    """
    model_key = model.strip()
    if not model_key:
        raise ValueError("model must be a non-empty string")
    if limit <= 0:
        return []

    if collection is None:
        collection = get_collection()

    cursor = collection.find(
        {f"sentiment.{model_key}": {"$exists": False}},
        {"_id": 0, "url": 1, "headline": 1, "title": 1},
    ).limit(limit)

    articles: list[dict[str, Any]] = []
    for doc in cursor:
        url = doc.get("url")
        if not url:
            continue
        # Support both CONTEXT.md's `headline` and legacy _map_article's `title`.
        headline = doc.get("headline") or doc.get("title") or ""
        articles.append({"url": url, "headline": headline})
    return articles


def set_sentiment_batch(
    model: str,
    scores_by_url: dict[str, dict[str, Any]],
    collection: Collection | None = None,
) -> int:
    """
    Bulk-update sentiment.<model> (with UTC scored_at) for a mapping of url -> payload.
    """
    model_key = model.strip()
    if not model_key:
        raise ValueError("model must be a non-empty string")
    if not scores_by_url:
        return 0

    if collection is None:
        collection = get_collection()

    scored_at = datetime.now(timezone.utc)
    operations: list[UpdateOne] = []
    for url, payload in scores_by_url.items():
        if not url:
            continue
        entry = dict(payload)
        entry.setdefault("scored_at", scored_at)
        operations.append(
            UpdateOne(
                {"url": url},
                {"$set": {f"sentiment.{model_key}": entry}},
            )
        )

    if not operations:
        return 0

    result = collection.bulk_write(operations, ordered=False)
    logger.info(
        "set_sentiment_batch(%s): updated %d of %d articles",
        model_key,
        result.modified_count,
        len(operations),
    )
    return result.modified_count


def check_connection() -> dict[str, Any]:
    """Check MongoDB connection and return server info and collections."""
    db = get_db()
    server_info = get_client().server_info()
    return {
        "status": "connected",
        "server_version": server_info.get("version"),
        "database": db.name,
        "collections": db.list_collection_names(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(check_connection(), indent=2, default=str))
