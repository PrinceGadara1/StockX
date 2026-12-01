"""
tests/test_vader_scorer.py

Offline unit tests for VADER scoring and MongoStore sentiment persistence (mongomock).
"""

from __future__ import annotations

import inspect

import mongomock
import pytest

from src.database import mongo_store
from src.nlp import vader_scorer


@pytest.fixture(autouse=True)
def _compat_mongomock_bulk_add_update(monkeypatch):
    # pymongo 4.19 passes sort=None from UpdateOne._add_to_bulk, which mongomock 4.3 lacks.
    orig = mongomock.collection.BulkOperationBuilder.add_update
    if "sort" in inspect.signature(orig).parameters:
        return

    def _wrapped(self, selector, doc, multi=False, upsert=False, collation=None, array_filters=None, hint=None, sort=None):
        return orig(
            self,
            selector,
            doc,
            multi=multi,
            upsert=upsert,
            collation=collation,
            array_filters=array_filters,
            hint=hint,
        )

    monkeypatch.setattr(mongomock.collection.BulkOperationBuilder, "add_update", _wrapped)


def _make_collection():
    return mongomock.MongoClient()["stockx_test"]["news_articles"]


def test_score_headline_positive_and_negative():
    pos = vader_scorer.score_headline("TCS wins huge contract, strong profit growth")
    neg = vader_scorer.score_headline("Company suffers terrible loss and fraud probe")

    assert set(pos.keys()) == {"compound", "pos", "neu", "neg"}
    assert pos["compound"] > 0.2
    assert pos["pos"] > pos["neg"]

    assert set(neg.keys()) == {"compound", "pos", "neu", "neg"}
    assert neg["compound"] < -0.2
    assert neg["neg"] > neg["pos"]


def test_score_headlines_preserves_order_and_handles_empty():
    scores = vader_scorer.score_headlines([
        "Excellent quarterly earnings beat",
        "",
        "Worst quarterly crash in years",
    ])
    assert len(scores) == 3
    assert scores[0]["compound"] > 0
    assert scores[1]["compound"] == 0.0
    assert scores[2]["compound"] < 0


def test_vader_analyzer_is_lazy_singleton():
    first = vader_scorer._get_analyzer()
    second = vader_scorer._get_analyzer()
    assert first is second


def test_null_sentiment_normalized_and_idempotent():
    coll = _make_collection()
    coll.insert_many([
        {
            "url": "https://example.com/1",
            "headline": "Reliance posts record profit",
            "sentiment": None,
        },
        {
            "url": "https://example.com/2",
            "headline": "Bank faces sharp losses",
            "sentiment": None,
        },
    ])

    first_norm = mongo_store.ensure_sentiment_objects(collection=coll)
    assert first_norm == 2

    second_norm = mongo_store.ensure_sentiment_objects(collection=coll)
    assert second_norm == 0

    for doc in coll.find():
        assert doc["sentiment"] == {}


def test_score_unscored_articles_is_idempotent():
    coll = _make_collection()
    coll.insert_many([
        {
            "url": "https://example.com/a",
            "headline": "Infosys delivers strong revenue beat",
            "sentiment": None,
        },
        {
            "url": "https://example.com/b",
            "headline": "Steel maker warns of severe downturn",
            "sentiment": None,
        },
    ])

    first = vader_scorer.score_unscored_articles(limit=10, collection=coll)
    assert first["normalized"] == 2
    assert first["found"] == 2
    assert first["scored"] == 2

    second = vader_scorer.score_unscored_articles(limit=10, collection=coll)
    assert second["normalized"] == 0
    assert second["found"] == 0
    assert second["scored"] == 0


def test_existing_fields_and_other_models_not_overwritten():
    coll = _make_collection()
    coll.insert_many([
        {
            "url": "https://example.com/keep-finbert",
            "headline": "HDFC Bank posts steady growth",
            "source": "Moneycontrol",
            "ticker": ["HDFCBANK"],
            "published_ist": "2026-11-16T10:00:00+05:30",
            "sentiment": {"finbert": {"score": 0.75, "label": "positive"}},
        },
        {
            "url": "https://example.com/already-vader",
            "headline": "Already scored headline",
            "sentiment": {"vader": {"compound": 0.99}},
        },
    ])

    res = vader_scorer.score_unscored_articles(limit=10, collection=coll)
    assert res["found"] == 1
    assert res["scored"] == 1

    doc1 = coll.find_one({"url": "https://example.com/keep-finbert"})
    assert doc1["source"] == "Moneycontrol"
    assert doc1["ticker"] == ["HDFCBANK"]
    assert doc1["published_ist"] == "2026-11-16T10:00:00+05:30"
    assert doc1["sentiment"]["finbert"] == {"score": 0.75, "label": "positive"}
    vader_payload = doc1["sentiment"]["vader"]
    assert set(vader_payload.keys()) == {"compound", "pos", "neu", "neg", "scored_at"}
    assert vader_payload["scored_at"] is not None

    doc2 = coll.find_one({"url": "https://example.com/already-vader"})
    assert doc2["sentiment"]["vader"] == {"compound": 0.99}
