"""
tests/test_finbert_scorer.py

Unit tests for FinBERT pure helpers and order restoration (offline), plus a
@pytest.mark.slow integration test that loads the real model.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.nlp import finbert_scorer


def test_probs_to_result_reads_arbitrary_id2label():
    # Intentionally reversed/non-Prosus order to verify no hardcoded indices.
    id2label = {0: "negative", 1: "neutral", 2: "positive"}
    probs = torch.tensor([0.10, 0.25, 0.65])

    res = finbert_scorer.probs_to_result(probs, id2label, model_name="fake/finbert")
    assert res["label"] == "positive"
    assert res["p_negative"] == pytest.approx(0.10)
    assert res["p_neutral"] == pytest.approx(0.25)
    assert res["p_positive"] == pytest.approx(0.65)
    assert res["score"] == pytest.approx(0.55)
    assert res["model"] == "fake/finbert"


def test_probs_to_result_handles_string_keys_and_prosus_order():
    id2label = {"0": "POSITIVE", "1": "NEGATIVE", "2": "NEUTRAL"}
    probs = torch.tensor([0.05, 0.80, 0.15])

    res = finbert_scorer.probs_to_result(probs, id2label)
    assert res["label"] == "negative"
    assert res["p_positive"] == pytest.approx(0.05)
    assert res["p_negative"] == pytest.approx(0.80)
    assert res["p_neutral"] == pytest.approx(0.15)
    assert res["score"] == pytest.approx(-0.75)


def test_probs_to_result_validates_inputs():
    with pytest.raises(ValueError):
        finbert_scorer.probs_to_result([0.5, 0.5], {0: "positive", 1: "negative", 2: "neutral"})
    with pytest.raises(ValueError):
        finbert_scorer.probs_to_result([0.5, 0.5], {0: "pos", 1: "neg"})


def test_make_batches_sorts_by_length_and_chunks():
    texts = ["medium len", "x", "a much longer financial headline here", "hi"]
    batches = finbert_scorer.make_batches(texts, batch_size=2)

    assert len(batches) == 2
    assert [len(b) for b in batches] == [2, 2]
    flattened = [item for batch in batches for item in batch]
    assert [idx for idx, _ in flattened] == [1, 3, 0, 2]
    assert finbert_scorer.make_batches([], batch_size=4) == []

    with pytest.raises(ValueError):
        finbert_scorer.make_batches(texts, batch_size=0)


def test_score_headlines_restores_original_order(monkeypatch):
    captured_calls: list[dict] = []

    class FakeTokenizer:
        def __call__(self, batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
            captured_calls.append(
                {
                    "texts": list(batch_texts),
                    "padding": padding,
                    "truncation": truncation,
                    "max_length": max_length,
                }
            )
            # Encode sentiment signal directly into input_ids so the fake model
            # returns distinct logits per headline regardless of batch order.
            ids = []
            for t in batch_texts:
                if "surge" in t:
                    ids.append([1, 0])
                elif "plunge" in t:
                    ids.append([2, 0])
                else:
                    ids.append([3, 0])
            tensor = torch.tensor(ids, dtype=torch.long)
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}

    class FakeModel:
        config = SimpleNamespace(id2label={0: "positive", 1: "negative", 2: "neutral"})

        def __call__(self, input_ids, attention_mask=None):
            logits = []
            for row in input_ids:
                code = int(row[0])
                if code == 1:
                    logits.append([5.0, -2.0, -2.0])  # positive
                elif code == 2:
                    logits.append([-2.0, 5.0, -2.0])  # negative
                else:
                    logits.append([-2.0, -2.0, 5.0])  # neutral
            return SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float32))

    monkeypatch.setattr(
        finbert_scorer,
        "get_finbert",
        lambda: (FakeTokenizer(), FakeModel(), torch.device("cpu")),
    )

    headlines = [
        "Very long positive headline about Reliance quarterly surge in profit",
        "plunge",
        "RBI steady policy",
        "Short surge",
    ]
    results = finbert_scorer.score_headlines(headlines, batch_size=2)

    assert [r["label"] for r in results] == ["positive", "negative", "neutral", "positive"]
    assert results[0]["score"] > 0.9
    assert results[1]["score"] < -0.9
    assert abs(results[2]["score"]) < 0.05
    assert results[3]["score"] > 0.9
    # Verify dynamic padding & truncation were enabled
    assert all(c["padding"] is True and c["truncation"] is True for c in captured_calls)
    # Verify batching sorted shortest first: ["plunge" (6), "Short surge" (11)], then ["RBI steady policy" (17), "Very long..."]
    assert captured_calls[0]["texts"] == ["plunge", "Short surge"]


@pytest.mark.slow
def test_real_finbert_scores_financial_headlines():
    results = finbert_scorer.score_headlines([
        "Reliance shares surge 8% on record profit",
        "Reliance shares plunge 8% after profit warning",
    ])
    assert len(results) == 2

    pos, neg = results
    assert pos["label"] == "positive"
    assert pos["score"] > 0.2
    assert neg["label"] == "negative"
    assert neg["score"] < -0.2

    for r in results:
        total_p = r["p_positive"] + r["p_neutral"] + r["p_negative"]
        assert total_p == pytest.approx(1.0, abs=1e-4)
