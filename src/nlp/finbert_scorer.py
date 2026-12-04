"""
src/nlp/finbert_scorer.py

FinBERT sentiment scorer with dynamic padding, length-sorted batching, and CLI diagnostics.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config.settings import (
    FINBERT_MODEL,
    HF_CACHE_DIR,
    NLP_BATCH_SIZE,
    NLP_DEVICE,
    NLP_MAX_LENGTH,
)
from src.database import mongo_store
from src.utils.logger import get_logger

logger = get_logger(__name__)

_finbert_bundle: tuple[Any, Any, torch.device] | None = None

_FALLBACK_HEADLINES = [
    "Reliance Industries Q3 net profit surges 18% beating street estimates",
    "Infosys cuts FY guidance amid weak discretionary IT spending",
    "HDFC Bank reports steady loan growth and stable asset quality",
    "SEBI slaps heavy fine on promoter entity over disclosure lapses",
    "TCS wins multi-year European banking digital transformation deal",
    "Tata Motors shares plunge 7% following cautious margin outlook",
    "RBI keeps repo rate unchanged at 6.5% with neutral stance",
    "FIIs turn net sellers as global bond yields spike",
    "Sun Pharma receives USFDA approval for generic specialty drug",
    "JSW Steel margins pressured by falling domestic steel prices",
]


def _resolve_device(device_pref: str = NLP_DEVICE) -> torch.device:
    """Resolve NLP_DEVICE setting ('auto', 'cpu', 'cuda', etc.) to a torch.device."""
    pref = device_pref.strip().lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def get_finbert() -> tuple[Any, Any, torch.device]:
    """
    Lazily load and cache the FinBERT tokenizer, sequence classifier, and device.
    """
    global _finbert_bundle
    if _finbert_bundle is None:
        HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        device = _resolve_device(NLP_DEVICE)
        logger.info(
            "Loading FinBERT model '%s' (cache_dir=%s, device=%s)",
            FINBERT_MODEL,
            HF_CACHE_DIR,
            device,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            FINBERT_MODEL, cache_dir=str(HF_CACHE_DIR)
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            FINBERT_MODEL, cache_dir=str(HF_CACHE_DIR)
        )
        model.to(device)
        model.eval()
        _finbert_bundle = (tokenizer, model, device)
        logger.info("Initialized FinBERT singleton on device=%s", device)
    return _finbert_bundle


def probs_to_result(
    probs: Sequence[float] | torch.Tensor,
    id2label: dict[int | str, str],
    model_name: str = FINBERT_MODEL,
) -> dict[str, Any]:
    """
    Convert a 1D probability vector into the StockX FinBERT result dict using id2label.
    """
    # Never hardcode label indices: different FinBERT checkpoints assign different
    # indices to positive/negative/neutral (e.g. ProsusAI/finbert vs finbert-tone).
    norm_id2label = {int(idx): str(lbl).strip().lower() for idx, lbl in id2label.items()}
    probs_list = [float(x) for x in probs]

    if len(probs_list) != len(norm_id2label):
        raise ValueError(
            f"Probability length ({len(probs_list)}) does not match id2label ({len(norm_id2label)})"
        )

    label_probs = {lbl: probs_list[idx] for idx, lbl in norm_id2label.items()}
    required = ("positive", "neutral", "negative")
    missing = [lbl for lbl in required if lbl not in label_probs]
    if missing:
        raise ValueError(f"id2label missing expected labels {missing}: {norm_id2label}")

    top_label = max(label_probs.items(), key=lambda kv: kv[1])[0]
    p_positive = label_probs["positive"]
    p_neutral = label_probs["neutral"]
    p_negative = label_probs["negative"]

    return {
        "label": top_label,
        "p_positive": p_positive,
        "p_neutral": p_neutral,
        "p_negative": p_negative,
        "score": p_positive - p_negative,
        "model": model_name,
    }


def make_batches(
    texts: list[str],
    batch_size: int = NLP_BATCH_SIZE,
) -> list[list[tuple[int, str]]]:
    """
    Pair texts with original indices, sort by length to minimize padding waste,
    and split into batches of size <= batch_size.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not texts:
        return []

    indexed_sorted = sorted(enumerate(texts), key=lambda item: len(item[1]))
    return [
        indexed_sorted[i : i + batch_size]
        for i in range(0, len(indexed_sorted), batch_size)
    ]


def score_headlines(
    texts: list[str],
    batch_size: int = NLP_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """
    Score a list of headlines with FinBERT and restore the original input order.
    """
    if not texts:
        return []

    clean_texts = ["" if text is None else str(text) for text in texts]
    batches = make_batches(clean_texts, batch_size=batch_size)
    tokenizer, model, device = get_finbert()
    id2label = model.config.id2label

    ordered_results: list[dict[str, Any] | None] = [None] * len(clean_texts)

    with torch.inference_mode():
        for batch in batches:
            orig_indices = [idx for idx, _ in batch]
            batch_texts = [text for _, text in batch]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=NLP_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu()

            for orig_idx, row_probs in zip(orig_indices, probs):
                ordered_results[orig_idx] = probs_to_result(
                    row_probs, id2label, model_name=FINBERT_MODEL
                )

    return [res for res in ordered_results if res is not None]


def score_headline(text: str) -> dict[str, Any]:
    """Score a single headline with FinBERT."""
    return score_headlines([text], batch_size=1)[0]


def _load_benchmark_headlines(n: int) -> tuple[list[str], int]:
    """Load up to n headlines from MongoDB, falling back to built-in examples if needed."""
    headlines: list[str] = []
    if n <= 0:
        return [], 0

    try:
        coll = mongo_store.get_collection()
        cursor = coll.find({}, {"_id": 0, "headline": 1, "title": 1}).limit(n)
        for doc in cursor:
            text = doc.get("headline") or doc.get("title") or ""
            if text:
                headlines.append(str(text))
    except Exception as exc:
        logger.warning("MongoDB unavailable for benchmark (%s); using fallback headlines", exc)

    from_mongo = len(headlines)
    if len(headlines) < n:
        needed = n - len(headlines)
        for i in range(needed):
            headlines.append(_FALLBACK_HEADLINES[i % len(_FALLBACK_HEADLINES)])

    return headlines[:n], from_mongo


def run_benchmark(n: int, batch_size: int = NLP_BATCH_SIZE) -> dict[str, Any]:
    """Warm up FinBERT once, benchmark batched inference, and compare with batch_size=1 on 20 headlines."""
    headlines, from_mongo = _load_benchmark_headlines(n)
    if not headlines:
        raise ValueError("n must be positive for --benchmark")

    _, _, device = get_finbert()

    # Warm-up batch excludes model download/load and first-pass allocator overhead.
    warmup_slice = headlines[: min(len(headlines), batch_size)]
    score_headlines(warmup_slice, batch_size=batch_size)

    t0 = time.perf_counter()
    score_headlines(headlines, batch_size=batch_size)
    batched_seconds = time.perf_counter() - t0
    batched_rate = len(headlines) / batched_seconds if batched_seconds > 0 else 0.0

    sample_20 = headlines[: min(20, len(headlines))]
    t1 = time.perf_counter()
    for headline in sample_20:
        score_headlines([headline], batch_size=1)
    single_seconds = time.perf_counter() - t1
    single_rate = len(sample_20) / single_seconds if single_seconds > 0 else 0.0

    summary = {
        "n": len(headlines),
        "from_mongo": from_mongo,
        "batch_size": batch_size,
        "device": str(device),
        "batched_seconds": batched_seconds,
        "batched_rate": batched_rate,
        "single_n": len(sample_20),
        "single_seconds": single_seconds,
        "single_rate": single_rate,
    }
    logger.info("FinBERT benchmark summary: %s", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinBERT scorer and diagnostics.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tokens", type=str, help="Inspect subword tokens and ids for a headline.")
    group.add_argument("--text", type=str, help="Score a single headline and print probabilities.")
    group.add_argument("--benchmark", type=int, metavar="N", help="Benchmark FinBERT on N headlines.")
    args = parser.parse_args()

    if args.tokens is not None:
        tokenizer, _, _ = get_finbert()
        encoded = tokenizer(args.tokens, truncation=True, max_length=NLP_MAX_LENGTH)
        ids = encoded["input_ids"]
        tokens = tokenizer.convert_ids_to_tokens(ids)
        print(f"Input  : {args.tokens}")
        print(f"Count  : {len(tokens)} tokens")
        for tok, tok_id in zip(tokens, ids):
            print(f"  {tok:<18} -> {tok_id}")
    elif args.text is not None:
        res = score_headline(args.text)
        print(f"Text      : {args.text}")
        print(f"Model     : {res['model']}")
        print(f"Label     : {res['label']}")
        print(f"Score     : {res['score']:+.4f}")
        print(f"p_positive: {res['p_positive']:.4f}")
        print(f"p_neutral : {res['p_neutral']:.4f}")
        print(f"p_negative: {res['p_negative']:.4f}")
    elif args.benchmark is not None:
        stats = run_benchmark(args.benchmark)
        print(
            f"Device: {stats['device']} | Headlines: {stats['n']} "
            f"(mongo={stats['from_mongo']}, fallback={stats['n'] - stats['from_mongo']})"
        )
        print(
            f"Batched (batch_size={stats['batch_size']}): "
            f"{stats['batched_seconds']:.3f}s ({stats['batched_rate']:.1f} headlines/sec)"
        )
        print(
            f"Unbatched loop (batch_size=1, n={stats['single_n']}): "
            f"{stats['single_seconds']:.3f}s ({stats['single_rate']:.1f} headlines/sec)"
        )
