"""
tests/test_score_news.py

Unit tests for src/nlp/score_news.py and `main.py score-news` using mongomock
and monkeypatched scorers.
"""

from __future__ import annotations

import copy
import logging
import sys

import mongomock
import pytest

import main as app_main
from src.database import mongo_store
from src.nlp import finbert_scorer, score_news, vader_scorer


@pytest.fixture()
def mock_collection(monkeypatch):
    """Provide an isolated mongomock collection compatible with pymongo bulk_write."""
    orig_add_update = mongomock.collection.BulkOperationBuilder.add_update

    def _compat_add_update(self, *args, sort=None, **kwargs):
        return orig_add_update(self, *args, **kwargs)

    monkeypatch.setattr(
        mongomock.collection.BulkOperationBuilder,
        "add_update",
        _compat_add_update,
    )

    orig_apply_update = mongomock.collection.Collection._apply_update_document

    def _isolated_apply_update(self, existing_document, spec, document, *args, **kwargs):
        # mongomock reuses the same update dict across update_many matches;
        # deepcopy avoids sharing one mutable {} reference across documents.
        return orig_apply_update(
            self, existing_document, spec, copy.deepcopy(document), *args, **kwargs
        )

    monkeypatch.setattr(
        mongomock.collection.Collection,
        "_apply_update_document",
        _isolated_apply_update,
    )

    client = mongomock.MongoClient()
    coll = client["stockx_test"]["news_articles"]
    monkeypatch.setattr(mongo_store, "get_collection", lambda *a, **kw: coll)
    return coll


def _seed_articles(coll, count: int) -> list[dict]:
    docs = []
    for idx in range(count):
        doc = {
            "url": f"https://example.com/news/{idx}",
            "headline": f"NIFTY stock update headline number {idx}",
            "tickers": ["RELIANCE"],
            "sentiment": None if idx % 2 == 0 else {},
        }
        docs.append(doc)
    coll.insert_many(docs)
    return docs


def _patch_scorers(monkeypatch, vader_compound: float = 0.25, finbert_score: float = 0.6):
    def fake_vader(texts: list[str]) -> list[dict[str, float]]:
        return [
            {"compound": vader_compound, "pos": 0.4, "neu": 0.6, "neg": 0.0}
            for _ in texts
        ]

    def fake_finbert(texts: list[str], batch_size: int = 32) -> list[dict]:
        return [
            {
                "label": "positive",
                "p_positive": 0.7,
                "p_neutral": 0.2,
                "p_negative": 0.1,
                "score": finbert_score,
                "model": "ProsusAI/finbert",
            }
            for _ in texts
        ]

    monkeypatch.setattr(vader_scorer, "score_headlines", fake_vader)
    monkeypatch.setattr(finbert_scorer, "score_headlines", fake_finbert)


def test_score_unscored_counts_and_both_models(mock_collection, monkeypatch):
    _seed_articles(mock_collection, 5)
    _patch_scorers(monkeypatch, vader_compound=0.35, finbert_score=0.55)

    res = score_news.score_unscored(
        model="both", limit=None, batch_size=2, collection=mock_collection
    )

    assert res["model"] == "both"
    assert res["rescore"] is False
    assert res["normalized"] == 3  # idx 0, 2, 4 had sentiment: None
    assert res["vader"]["found"] == 5
    assert res["vader"]["scored"] == 5
    assert res["vader"]["failed"] == 0
    assert res["vader"]["chunks_ok"] == 3
    assert res["vader"]["chunks_failed"] == 0
    assert res["finbert"]["found"] == 5
    assert res["finbert"]["scored"] == 5
    assert res["finbert"]["failed"] == 0
    assert res["finbert"]["chunks_ok"] == 3
    assert res["finbert"]["chunks_failed"] == 0
    assert res["found"] == 10
    assert res["scored"] == 10
    assert res["failed"] == 0

    docs = list(mock_collection.find({}))
    assert len(docs) == 5
    for doc in docs:
        assert doc["sentiment"]["vader"]["compound"] == pytest.approx(0.35)
        assert "scored_at" in doc["sentiment"]["vader"]
        assert doc["sentiment"]["finbert"]["score"] == pytest.approx(0.55)
        assert "scored_at" in doc["sentiment"]["finbert"]


def test_score_unscored_respects_limit(mock_collection, monkeypatch):
    _seed_articles(mock_collection, 5)
    _patch_scorers(monkeypatch)

    res = score_news.score_unscored(
        model="vader", limit=3, batch_size=2, collection=mock_collection
    )

    assert res["vader"]["found"] == 3
    assert res["vader"]["scored"] == 3
    assert mock_collection.count_documents({"sentiment.vader": {"$exists": True}}) == 3
    assert mock_collection.count_documents({"sentiment.vader": {"$exists": False}}) == 2


def test_score_unscored_idempotent_second_run(mock_collection, monkeypatch):
    _seed_articles(mock_collection, 4)
    _patch_scorers(monkeypatch, vader_compound=0.4, finbert_score=0.5)

    first = score_news.score_unscored(
        model="both", limit=None, batch_size=2, collection=mock_collection
    )
    assert first["scored"] == 8

    # Change scorer outputs; a second non-rescore run must touch 0 documents.
    _patch_scorers(monkeypatch, vader_compound=-0.9, finbert_score=-0.8)
    second = score_news.score_unscored(
        model="both", limit=None, batch_size=2, collection=mock_collection
    )

    assert second["found"] == 0
    assert second["scored"] == 0
    assert second["vader"]["scored"] == 0
    assert second["finbert"]["scored"] == 0
    for doc in mock_collection.find({}):
        assert doc["sentiment"]["vader"]["compound"] == pytest.approx(0.4)
        assert doc["sentiment"]["finbert"]["score"] == pytest.approx(0.5)


def test_failing_chunk_does_not_stop_later_chunks(mock_collection, monkeypatch, caplog):
    _seed_articles(mock_collection, 6)
    calls = {"n": 0}

    def flaky_vader(texts: list[str]) -> list[dict[str, float]]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated scorer failure in chunk 2")
        return [{"compound": 0.2, "pos": 0.2, "neu": 0.8, "neg": 0.0} for _ in texts]

    monkeypatch.setattr(vader_scorer, "score_headlines", flaky_vader)

    with caplog.at_level(logging.INFO):
        res = score_news.score_unscored(
            model="vader", limit=None, batch_size=2, collection=mock_collection
        )

    assert calls["n"] == 3
    assert res["vader"]["found"] == 6
    assert res["vader"]["scored"] == 4
    assert res["vader"]["failed"] == 2
    assert res["vader"]["chunks_ok"] == 2
    assert res["vader"]["chunks_failed"] == 1
    assert mock_collection.count_documents({"sentiment.vader": {"$exists": True}}) == 4
    assert mock_collection.count_documents({"sentiment.vader": {"$exists": False}}) == 2
    assert "simulated scorer failure in chunk 2" in caplog.text

    # Re-running recovers only the 2 articles from the failed chunk.
    calls["n"] = 0
    monkeypatch.setattr(
        vader_scorer,
        "score_headlines",
        lambda texts: [{"compound": 0.2, "pos": 0.2, "neu": 0.8, "neg": 0.0} for _ in texts],
    )
    recovery = score_news.score_unscored(
        model="vader", limit=None, batch_size=2, collection=mock_collection
    )
    assert recovery["vader"]["found"] == 2
    assert recovery["vader"]["scored"] == 2
    assert mock_collection.count_documents({"sentiment.vader": {"$exists": True}}) == 6


def test_rescore_overwrites_existing_scores(mock_collection, monkeypatch):
    _seed_articles(mock_collection, 4)
    _patch_scorers(monkeypatch, vader_compound=0.1, finbert_score=0.2)

    first = score_news.score_unscored(
        model="both", limit=None, batch_size=2, collection=mock_collection
    )
    assert first["scored"] == 8

    _patch_scorers(monkeypatch, vader_compound=0.95, finbert_score=-0.75)
    rescored = score_news.score_unscored(
        model="vader",
        limit=None,
        batch_size=2,
        rescore=True,
        collection=mock_collection,
    )

    assert rescored["rescore"] is True
    assert rescored["vader"]["found"] == 4
    assert rescored["vader"]["scored"] == 4
    for doc in mock_collection.find({}):
        assert doc["sentiment"]["vader"]["compound"] == pytest.approx(0.95)
        # Unrequested finbert field remains intact.
        assert doc["sentiment"]["finbert"]["score"] == pytest.approx(0.2)


def test_empty_headline_scores_without_crashing(mock_collection):
    mock_collection.insert_many(
        [
            {"url": "https://example.com/empty", "headline": "", "sentiment": None},
            {
                "url": "https://example.com/good",
                "headline": "TCS profit surges strongly",
                "sentiment": None,
            },
        ]
    )

    res = score_news.score_unscored(
        model="vader", limit=None, batch_size=2, collection=mock_collection
    )
    assert res["vader"]["scored"] == 2
    empty_doc = mock_collection.find_one({"url": "https://example.com/empty"})
    assert empty_doc["sentiment"]["vader"]["compound"] == 0.0


def test_main_cli_score_news_wires_arguments(mock_collection, monkeypatch):
    _seed_articles(mock_collection, 4)
    _patch_scorers(monkeypatch, vader_compound=0.5, finbert_score=0.7)

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "score-news", "--model", "both", "--limit", "3", "--rescore"],
    )
    app_main.main()

    assert mock_collection.count_documents({"sentiment.vader": {"$exists": True}}) == 3
    assert mock_collection.count_documents({"sentiment.finbert": {"$exists": True}}) == 3
