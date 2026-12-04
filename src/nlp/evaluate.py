"""
src/nlp/evaluate.py

Evaluate VADER and FinBERT sentiment predictions against a blind human-labelled CSV.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import math
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymongo.collection import Collection
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config.settings import DATA_DIR, PROJECT_ROOT
from src.database import mongo_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

LABELS = ["positive", "neutral", "negative"]
_VALID_LABELS = set(LABELS)
_WILSON_Z_95 = 1.959963984540054

DEFAULT_CSV_PATH = DATA_DIR / "labels" / "sentiment_eval_50.csv"
DEFAULT_JSON_PATH = PROJECT_ROOT / "reports" / "sentiment_eval.json"
DEFAULT_PNG_PATH = PROJECT_ROOT / "reports" / "sentiment_eval_cm.png"


def vader_compound_to_label(compound: float) -> str:
    """Map VADER compound score to sentiment label using standard +/-0.05 thresholds."""
    score = float(compound)
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"


def wilson_interval(
    successes: int,
    total: int,
    z: float = _WILSON_Z_95,
) -> tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive for Wilson interval")
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be in [0, {total}]")

    p_hat = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat)) / total + z2 / (4.0 * total * total))
    ) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def load_and_validate_labels(csv_path: Path | str) -> list[dict[str, str]]:
    """
    Load the labelled evaluation CSV and validate all labels.

    Raises:
        FileNotFoundError: If csv_path does not exist.
        ValueError: If required columns are missing, CSV is empty, or any rows have
            blank or invalid labels (reporting every offending CSV row number).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Labelled evaluation CSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"CSV file {path} has no header row")
        required = {"url", "label"}
        missing_cols = required - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(
                f"CSV file {path} missing required columns: {sorted(missing_cols)}"
            )

        rows: list[dict[str, str]] = []
        bad_rows: list[str] = []
        # CSV line 1 is header, so first data row is row 2.
        for csv_row_num, raw in enumerate(reader, start=2):
            url = str(raw.get("url") or "").strip()
            raw_label = str(raw.get("label") or "").strip()
            norm_label = raw_label.lower()

            if not raw_label:
                bad_rows.append(f"row {csv_row_num} (blank)")
            elif norm_label not in _VALID_LABELS:
                bad_rows.append(f"row {csv_row_num} (invalid: {raw_label!r})")

            if not url:
                bad_rows.append(f"row {csv_row_num} (missing url)")

            rows.append(
                {
                    "url": url,
                    "headline": str(raw.get("headline") or "").strip(),
                    "source": str(raw.get("source") or "").strip(),
                    "ticker": str(raw.get("ticker") or "").strip(),
                    "label": norm_label,
                }
            )

    if bad_rows:
        raise ValueError(
            f"Found {len(bad_rows)} invalid/blank label issue(s) in {path}: "
            + ", ".join(bad_rows)
        )
    if not rows:
        raise ValueError(f"Labelled CSV {path} contains 0 data rows")

    return rows


def compute_model_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = LABELS,
) -> dict[str, Any]:
    """Compute accuracy, 95% Wilson CI, per-class P/R/F1, macro-F1, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute metrics on 0 samples")

    label_list = list(labels)
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct / n
    ci_low, ci_high = wilson_interval(correct, n)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_list,
        zero_division=0,
    )
    per_class: dict[str, dict[str, Any]] = {}
    for idx, lbl in enumerate(label_list):
        per_class[lbl] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    macro_f1 = float(np.mean(f1))
    cm = confusion_matrix(y_true, y_pred, labels=label_list).tolist()

    return {
        "n": n,
        "correct": correct,
        "accuracy": accuracy,
        "wilson_95_ci": [ci_low, ci_high],
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def _build_verdict(
    vader_metrics: dict[str, Any],
    finbert_metrics: dict[str, Any],
    n: int,
) -> tuple[str, str]:
    """Build a plain-language verdict and an explicit small-sample uncertainty note."""
    fb_f1 = finbert_metrics["macro_f1"]
    va_f1 = vader_metrics["macro_f1"]
    fb_acc = finbert_metrics["accuracy"]
    va_acc = vader_metrics["accuracy"]

    if fb_f1 > va_f1 + 1e-6 or (abs(fb_f1 - va_f1) <= 1e-6 and fb_acc > va_acc + 1e-6):
        verdict = (
            f"Verdict: FinBERT outperforms VADER on this labelled sample "
            f"(macro-F1 {fb_f1:.3f} vs {va_f1:.3f}; accuracy {fb_acc:.1%} vs {va_acc:.1%})."
        )
    elif va_f1 > fb_f1 + 1e-6 or (abs(fb_f1 - va_f1) <= 1e-6 and va_acc > fb_acc + 1e-6):
        verdict = (
            f"Verdict: VADER outperforms FinBERT on this labelled sample "
            f"(macro-F1 {va_f1:.3f} vs {fb_f1:.3f}; accuracy {va_acc:.1%} vs {fb_acc:.1%})."
        )
    else:
        verdict = (
            f"Verdict: FinBERT and VADER perform identically on this labelled sample "
            f"(macro-F1 {fb_f1:.3f}; accuracy {fb_acc:.1%})."
        )

    uncertainty_note = (
        f"Note: With n={n} samples, the 95% Wilson confidence intervals are wide "
        f"(roughly +/-10-14 percentage points at n=50), so small differences may reflect sampling noise."
    )
    return verdict, uncertainty_note


def evaluate_predictions(
    y_true: Sequence[str],
    vader_preds: Sequence[str],
    finbert_preds: Sequence[str],
) -> dict[str, Any]:
    """Evaluate paired VADER and FinBERT label predictions against ground-truth labels."""
    n = len(y_true)
    if len(vader_preds) != n or len(finbert_preds) != n:
        raise ValueError("y_true, vader_preds, and finbert_preds must have equal length")

    for seq_name, seq in (
        ("y_true", y_true),
        ("vader_preds", vader_preds),
        ("finbert_preds", finbert_preds),
    ):
        invalid = [val for val in seq if val not in _VALID_LABELS]
        if invalid:
            raise ValueError(f"Invalid labels in {seq_name}: {invalid}")

    vader_metrics = compute_model_metrics(y_true, vader_preds, labels=LABELS)
    finbert_metrics = compute_model_metrics(y_true, finbert_preds, labels=LABELS)
    verdict, uncertainty_note = _build_verdict(vader_metrics, finbert_metrics, n)

    class_distribution = {lbl: sum(1 for y in y_true if y == lbl) for lbl in LABELS}
    return {
        "n_samples": n,
        "labels_order": list(LABELS),
        "class_distribution": class_distribution,
        "vader": vader_metrics,
        "finbert": finbert_metrics,
        "verdict": verdict,
        "uncertainty_note": uncertainty_note,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def save_confusion_matrix_plot(
    report: dict[str, Any],
    png_path: Path | str = DEFAULT_PNG_PATH,
) -> Path:
    """Render and save side-by-side VADER vs FinBERT confusion matrices as a PNG."""
    out_path = Path(png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = report["labels_order"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)

    panels = [
        ("VADER", report["vader"], axes[0]),
        ("FinBERT", report["finbert"], axes[1]),
    ]
    max_val = max(
        max(max(row) for row in report["vader"]["confusion_matrix"]),
        max(max(row) for row in report["finbert"]["confusion_matrix"]),
        1,
    )

    for title, metrics, ax in panels:
        cm = np.array(metrics["confusion_matrix"], dtype=int)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=max_val)
        ax.set_title(
            f"{title}\nAcc {metrics['accuracy']:.1%} | Macro-F1 {metrics['macro_f1']:.3f}",
            fontsize=11,
        )
        ticks = np.arange(len(labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=20)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        thresh = max_val / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )

    fig.colorbar(im, ax=axes, shrink=0.82, label="Articles")
    fig.suptitle(
        f"Sentiment Evaluation Confusion Matrices (n={report['n_samples']})",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def format_report(report: dict[str, Any]) -> str:
    """Format evaluation metrics, confusion matrices, and verdict as readable text."""
    labels = report["labels_order"]
    lines = [
        f"=== Sentiment Evaluation (n={report['n_samples']}) ===",
        f"True label counts: {report['class_distribution']}",
        "",
    ]
    for model_name in ("vader", "finbert"):
        m = report[model_name]
        lo, hi = m["wilson_95_ci"]
        lines.append(
            f"[{model_name.upper()}] Accuracy: {m['accuracy']:.1%} "
            f"({m['correct']}/{m['n']}) | 95% Wilson CI: [{lo:.1%}, {hi:.1%}] | "
            f"Macro-F1: {m['macro_f1']:.3f}"
        )
        lines.append("  Class       Precision  Recall     F1  Support")
        for lbl in labels:
            c = m["per_class"][lbl]
            lines.append(
                f"  {lbl:<10}  {c['precision']:9.3f}  {c['recall']:6.3f}  {c['f1']:6.3f}  {c['support']:7d}"
            )
        lines.append(f"  Confusion matrix (rows=true, cols=pred; order={labels}):")
        for lbl, row in zip(labels, m["confusion_matrix"]):
            lines.append(f"    {lbl:<10} {row}")
        lines.append("")

    lines.append(report["verdict"])
    lines.append(report["uncertainty_note"])
    return "\n".join(lines)


def _fetch_model_predictions(
    rows: list[dict[str, str]],
    collection: Collection,
) -> tuple[list[str], list[str]]:
    """Fetch stored VADER and FinBERT predictions from MongoDB matching CSV URLs."""
    urls = [row["url"] for row in rows]
    docs = collection.find(
        {"url": {"$in": urls}},
        {"_id": 0, "url": 1, "sentiment.vader": 1, "sentiment.finbert": 1},
    )
    by_url = {doc["url"]: doc for doc in docs if doc.get("url")}

    missing_urls = [url for url in urls if url not in by_url]
    if missing_urls:
        raise ValueError(
            f"{len(missing_urls)} CSV URL(s) not found in MongoDB: {missing_urls[:5]}"
        )

    vader_preds: list[str] = []
    finbert_preds: list[str] = []
    incomplete: list[str] = []
    for url in urls:
        sent = by_url[url].get("sentiment") or {}
        vader_obj = sent.get("vader")
        finbert_obj = sent.get("finbert")
        if not vader_obj or not finbert_obj or "compound" not in vader_obj or "label" not in finbert_obj:
            incomplete.append(url)
            continue
        vader_preds.append(vader_compound_to_label(vader_obj["compound"]))
        fb_label = str(finbert_obj["label"]).strip().lower()
        if fb_label not in _VALID_LABELS:
            raise ValueError(f"Unexpected FinBERT label {fb_label!r} for url={url}")
        finbert_preds.append(fb_label)

    if incomplete:
        raise ValueError(
            f"{len(incomplete)} article(s) missing vader/finbert scores in MongoDB: {incomplete[:5]}"
        )
    return vader_preds, finbert_preds


def evaluate_csv(
    csv_path: Path | str = DEFAULT_CSV_PATH,
    json_path: Path | str = DEFAULT_JSON_PATH,
    png_path: Path | str = DEFAULT_PNG_PATH,
    collection: Collection | None = None,
) -> dict[str, Any]:
    """
    Load and validate the labelled CSV, compare VADER and FinBERT predictions
    from MongoDB, and save JSON + PNG reports.
    """
    rows = load_and_validate_labels(csv_path)
    coll = collection if collection is not None else mongo_store.get_collection()
    vader_preds, finbert_preds = _fetch_model_predictions(rows, coll)
    y_true = [row["label"] for row in rows]

    report = evaluate_predictions(y_true, vader_preds, finbert_preds)

    out_json = Path(json_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    out_png = save_confusion_matrix_plot(report, png_path=png_path)
    report["json_path"] = str(out_json)
    report["png_path"] = str(out_png)

    logger.info(
        "Evaluation complete (n=%d): VADER acc=%.3f macro_f1=%.3f | FinBERT acc=%.3f macro_f1=%.3f",
        report["n_samples"],
        report["vader"]["accuracy"],
        report["vader"]["macro_f1"],
        report["finbert"]["accuracy"],
        report["finbert"]["macro_f1"],
    )
    logger.info("Saved JSON report to %s and confusion matrix PNG to %s", out_json, out_png)
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for evaluate."""
    parser = argparse.ArgumentParser(
        description="Evaluate VADER and FinBERT against a human-labelled CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"Input labelled CSV path (default: {DEFAULT_CSV_PATH}).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_PATH,
        help=f"Output JSON report path (default: {DEFAULT_JSON_PATH}).",
    )
    parser.add_argument(
        "--png-out",
        type=Path,
        default=DEFAULT_PNG_PATH,
        help=f"Output confusion matrix PNG path (default: {DEFAULT_PNG_PATH}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for sentiment model evaluation."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return evaluate_csv(
        csv_path=args.csv,
        json_path=args.json_out,
        png_path=args.png_out,
    )


if __name__ == "__main__":
    result = main()
    print(format_report(result))
    print(f"\nSaved JSON: {result['json_path']}")
    print(f"Saved PNG : {result['png_path']}")
