"""
tests/test_evaluate.py

Unit tests for src/nlp/eval_sample.py and src/nlp/evaluate.py.
"""

from __future__ import annotations

import csv
import json

import mongomock
import pytest

from src.nlp import eval_sample, evaluate


def test_vader_threshold_mapping():
    assert evaluate.vader_compound_to_label(0.05) == "positive"
    assert evaluate.vader_compound_to_label(0.85) == "positive"
    assert evaluate.vader_compound_to_label(0.0499) == "neutral"
    assert evaluate.vader_compound_to_label(0.0) == "neutral"
    assert evaluate.vader_compound_to_label(-0.0499) == "neutral"
    assert evaluate.vader_compound_to_label(-0.05) == "negative"
    assert evaluate.vader_compound_to_label(-0.9) == "negative"


def test_evaluate_predictions_known_confusion_matrix_and_f1():
    # Label order: [positive, neutral, negative]
    # True: 3 positive, 2 neutral, 2 negative (n=7)
    y_true = [
        "positive", "positive", "positive",
        "neutral", "neutral",
        "negative", "negative",
    ]
    # FinBERT predictions:
    #   true positive -> 2 positive, 1 neutral
    #   true neutral  -> 1 positive, 1 neutral
    #   true negative -> 2 negative
    # Confusion matrix rows=[pos, neu, neg], cols=[pos, neu, neg]:
    #   [[2, 1, 0],
    #    [1, 1, 0],
    #    [0, 0, 2]]
    # Per-class:
    #   positive: P=2/3, R=2/3, F1=2/3
    #   neutral : P=1/2, R=1/2, F1=1/2
    #   negative: P=1.0, R=1.0, F1=1.0
    # Macro-F1 = (2/3 + 1/2 + 1) / 3 = 13/18
    finbert_preds = [
        "positive", "positive", "neutral",
        "positive", "neutral",
        "negative", "negative",
    ]
    # VADER predictions: 3/7 correct
    vader_preds = [
        "positive", "neutral", "neutral",
        "neutral", "negative",
        "neutral", "negative",
    ]

    report = evaluate.evaluate_predictions(y_true, vader_preds, finbert_preds)

    assert report["n_samples"] == 7
    assert report["labels_order"] == ["positive", "neutral", "negative"]

    fb = report["finbert"]
    assert fb["correct"] == 5
    assert fb["accuracy"] == pytest.approx(5 / 7)
    lo, hi = fb["wilson_95_ci"]
    assert 0.0 < lo < fb["accuracy"] < hi < 1.0
    assert fb["confusion_matrix"] == [
        [2, 1, 0],
        [1, 1, 0],
        [0, 0, 2],
    ]
    assert fb["per_class"]["positive"]["precision"] == pytest.approx(2 / 3)
    assert fb["per_class"]["positive"]["recall"] == pytest.approx(2 / 3)
    assert fb["per_class"]["positive"]["f1"] == pytest.approx(2 / 3)
    assert fb["per_class"]["neutral"]["f1"] == pytest.approx(0.5)
    assert fb["per_class"]["negative"]["f1"] == pytest.approx(1.0)
    assert fb["macro_f1"] == pytest.approx(13 / 18)

    va = report["vader"]
    assert va["correct"] == 3
    assert va["accuracy"] == pytest.approx(3 / 7)
    assert va["confusion_matrix"] == [
        [1, 2, 0],
        [0, 1, 1],
        [0, 1, 1],
    ]
    assert "FinBERT outperforms VADER" in report["verdict"]
    assert "n=7" in report["uncertainty_note"]


def test_load_and_validate_labels_reports_blank_and_invalid_rows(tmp_path):
    csv_file = tmp_path / "labels.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=eval_sample.CSV_COLUMNS)
        writer.writeheader()
        writer.writerow({"url": "https://ex/1", "headline": "h1", "source": "s", "ticker": "TCS", "label": "Positive"})
        writer.writerow({"url": "https://ex/2", "headline": "h2", "source": "s", "ticker": "TCS", "label": ""})
        writer.writerow({"url": "https://ex/3", "headline": "h3", "source": "s", "ticker": "TCS", "label": "bullish"})
        writer.writerow({"url": "https://ex/4", "headline": "h4", "source": "s", "ticker": "TCS", "label": "  "})

    with pytest.raises(ValueError) as exc_info:
        evaluate.load_and_validate_labels(csv_file)

    msg = str(exc_info.value)
    assert "row 3 (blank)" in msg
    assert "row 4 (invalid: 'bullish')" in msg
    assert "row 5 (blank)" in msg


def test_load_and_validate_labels_case_insensitive_success(tmp_path):
    csv_file = tmp_path / "labels_ok.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=eval_sample.CSV_COLUMNS)
        writer.writeheader()
        writer.writerow({"url": "https://ex/1", "headline": "h1", "source": "s", "ticker": "TCS", "label": " Positive "})
        writer.writerow({"url": "https://ex/2", "headline": "h2", "source": "s", "ticker": "TCS", "label": "NEUTRAL"})
        writer.writerow({"url": "https://ex/3", "headline": "h3", "source": "s", "ticker": "TCS", "label": "negative"})

    rows = evaluate.load_and_validate_labels(csv_file)
    assert [row["label"] for row in rows] == ["positive", "neutral", "negative"]


def test_eval_sample_dedup_blind_and_no_overwrite(tmp_path):
    coll = mongomock.MongoClient()["stockx_test"]["news_articles"]
    coll.insert_many(
        [
            {
                "url": "https://ex/1",
                "headline": "Reliance profit surges 20%",
                "source": "ET",
                "tickers": ["RELIANCE"],
                "sentiment": {"vader": {"compound": 0.6}, "finbert": {"label": "positive"}},
            },
            {
                # Duplicate headline after whitespace/case normalization
                "url": "https://ex/2",
                "headline": "  reliance   profit surges 20% ",
                "source": "MC",
                "tickers": ["RELIANCE"],
                "sentiment": {"vader": {"compound": 0.6}, "finbert": {"label": "positive"}},
            },
            {
                # Missing finbert -> must be excluded
                "url": "https://ex/3",
                "headline": "Only VADER scored article",
                "source": "ET",
                "tickers": ["INFY"],
                "sentiment": {"vader": {"compound": 0.1}},
            },
            {
                "url": "https://ex/4",
                "headline": "TCS guidance cut worries street",
                "source": "BS",
                "tickers": ["TCS"],
                "sentiment": {"vader": {"compound": -0.5}, "finbert": {"label": "negative"}},
            },
        ]
    )

    out_csv = tmp_path / "sentiment_eval_50.csv"
    summary = eval_sample.sample_eval_articles(
        output_path=out_csv, n=50, random_state=42, force=False, collection=coll
    )
    assert summary["eligible_raw"] == 3
    assert summary["eligible_deduped"] == 2
    assert summary["sampled"] == 2

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["url", "headline", "source", "ticker", "label"]
        rows = list(reader)
    assert len(rows) == 2
    assert all(row["label"] == "" for row in rows)
    assert {row["url"] for row in rows} == {"https://ex/1", "https://ex/4"}

    # Refuses overwrite unless force=True
    with pytest.raises(FileExistsError):
        eval_sample.sample_eval_articles(
            output_path=out_csv, n=50, random_state=42, force=False, collection=coll
        )
    forced = eval_sample.sample_eval_articles(
        output_path=out_csv, n=50, random_state=42, force=True, collection=coll
    )
    assert forced["sampled"] == 2


def test_evaluate_csv_end_to_end_saves_json_and_png(tmp_path):
    coll = mongomock.MongoClient()["stockx_test"]["news_articles"]
    coll.insert_many(
        [
            {
                "url": "https://ex/1",
                "headline": "Profit surges",
                "sentiment": {"vader": {"compound": 0.5}, "finbert": {"label": "positive"}},
            },
            {
                "url": "https://ex/2",
                "headline": "Board meets Friday",
                "sentiment": {"vader": {"compound": 0.0}, "finbert": {"label": "neutral"}},
            },
            {
                "url": "https://ex/3",
                "headline": "Losses widen",
                "sentiment": {"vader": {"compound": -0.4}, "finbert": {"label": "negative"}},
            },
        ]
    )

    csv_file = tmp_path / "eval.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=eval_sample.CSV_COLUMNS)
        writer.writeheader()
        writer.writerow({"url": "https://ex/1", "headline": "Profit surges", "source": "ET", "ticker": "TCS", "label": "positive"})
        writer.writerow({"url": "https://ex/2", "headline": "Board meets Friday", "source": "ET", "ticker": "INFY", "label": "neutral"})
        writer.writerow({"url": "https://ex/3", "headline": "Losses widen", "source": "BS", "ticker": "SBIN", "label": "negative"})

    json_out = tmp_path / "reports" / "sentiment_eval.json"
    png_out = tmp_path / "reports" / "sentiment_eval_cm.png"

    report = evaluate.evaluate_csv(
        csv_path=csv_file,
        json_path=json_out,
        png_path=png_out,
        collection=coll,
    )
    assert json_out.exists()
    assert png_out.exists() and png_out.stat().st_size > 0

    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["n_samples"] == 3
    assert saved["vader"]["accuracy"] == 1.0
    assert saved["finbert"]["macro_f1"] == 1.0
    text = evaluate.format_report(report)
    assert "Wilson CI" in text
    assert "Verdict:" in text
