"""
src/pipeline/pipeline_runner.py

Step 1.4 — Automated Data Pipelines.

This module is the *pure orchestration layer*: it wires together every
Stage 1 component (downloader, indicators, snapshot, DB loader,
fundamentals) into one deterministic, top-to-bottom pipeline run.

Design decisions
----------------
* **No scheduler code here.** The scheduler (scheduler.py) calls
  `run_full_pipeline()`. Keeping scheduling out of the runner means you
  can call `run_full_pipeline()` directly from a test, cron job, or CLI
  without importing APScheduler at all.

* **Module-level imports.** All collaborator functions are imported at the
  top of this file, not lazily inside each stage.  Two benefits:
  (1) import errors surface immediately at startup, not silently at the
  moment a stage fires;
  (2) tests can patch `src.pipeline.pipeline_runner.<name>` — the standard
  `mock.patch` rule: patch where the name is *used*, not where it is
  *defined*.

* **Stage-level error isolation.** Each stage is wrapped in a broad
  try/except inside `run_full_pipeline()`.  A failure in, say, the news
  snapshot does not abort the OHLCV stage that already succeeded.  We
  collect a per-stage result dict and return it so the caller (scheduler
  or CLI) can report what failed.

* **Idempotent by default.** Every underlying function (insert_ohlcv,
  load_news_from_snapshot, upsert_fundamentals) uses DO NOTHING / upsert
  semantics, so re-running the pipeline on the same data is safe.

Run directly (triggers one full pipeline execution):
    python -m src.pipeline.pipeline_runner
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import (
    NIFTY_50_TICKERS,
    RAW_DATA_DIR,
    SNAPSHOT_DIR,
    PIPELINE_STAGES,
)
# ---------------------------------------------------------------------------
# Module-level imports — all patchable at src.pipeline.pipeline_runner.<name>
# ---------------------------------------------------------------------------
from src.analytics.compute_indicators import load_all_stocks, compute_stock_metrics
from src.data_ingestion.download_nifty50 import download_all
from src.data_ingestion.fetch_fundamentals import fetch_and_store_fundamentals
from src.data_ingestion.load_to_db import (
    load_ohlcv_from_csv_dir,
    load_news_from_snapshot,
)
from src.data_ingestion.snapshot_builder import build_daily_snapshot, save_snapshot
from src.database.data_store import DataStore
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Type alias for stage results — each stage returns a dict of metrics.
StageResult = dict[str, Any]


# ---------------------------------------------------------------------------
# Individual stage functions
# ---------------------------------------------------------------------------

def stage_download_ohlcv(tickers: list[str] | None = None) -> StageResult:
    """
    Stage 1: Download latest OHLCV bars from yfinance and write to CSV.

    Re-uses download_all() from Step 1.1 — the daily run passes period='5d'
    so it only fetches the last week (fast), then the existing DO NOTHING
    dedup in insert_ohlcv prevents double-counting.

    Returns a dict: {'succeeded': int, 'failed': int, 'total_rows': int}
    """
    logger.info("[Stage 1/5] Downloading OHLCV data...")
    tickers = tickers or NIFTY_50_TICKERS
    results = download_all(tickers=tickers)

    succeeded = sum(1 for v in results.values() if v > 0)
    failed = len(results) - succeeded
    total_rows = sum(results.values())

    logger.info("[Stage 1/5] Complete — succeeded=%d failed=%d rows=%d",
                succeeded, failed, total_rows)
    return {"succeeded": succeeded, "failed": failed, "total_rows": total_rows}


def stage_compute_indicators() -> StageResult:
    """
    Stage 2: Load all CSVs from RAW_DATA_DIR, compute SMA / RSI / MACD /
    Bollinger Bands, and persist the indicator rows to TimescaleDB via
    DataStore.insert_indicators().

    Returns a dict: {'stocks_processed': int, 'rows_inserted': int}
    """
    logger.info("[Stage 2/5] Computing technical indicators...")

    stocks = load_all_stocks()
    if not stocks:
        logger.warning("[Stage 2/5] No CSV data found — skipping indicators stage")
        return {"stocks_processed": 0, "rows_inserted": 0}

    total_inserted = 0
    with DataStore() as ds:
        for symbol, df in stocks.items():
            enriched = compute_stock_metrics(df)

            # Build the DataFrame the DataStore expects: symbol + timestamp + indicator cols.
            ind_df = pd.DataFrame({
                "symbol":    symbol,
                "timestamp": enriched["date"],
                "sma_20":    enriched.get("sma_20"),
                "sma_50":    enriched.get("sma_50"),
                "sma_200":   enriched.get("sma_200"),
            })

            # Extend with RSI/MACD/BB columns if present in future iterations
            # of compute_stock_metrics; store None so the schema stays forward-
            # compatible without code changes here.
            for col in ("rsi_14", "macd", "macd_signal", "macd_hist",
                        "bb_upper", "bb_middle", "bb_lower"):
                ind_df[col] = enriched.get(col, None)

            try:
                n = ds.insert_indicators(ind_df)
                total_inserted += n
            except Exception as exc:
                logger.error("[Stage 2/5] insert_indicators failed for %s: %s", symbol, exc)

    logger.info("[Stage 2/5] Complete — %d stocks, %d new indicator rows",
                len(stocks), total_inserted)
    return {"stocks_processed": len(stocks), "rows_inserted": total_inserted}


def stage_build_snapshot() -> StageResult:
    """
    Stage 3: Build the daily JSON snapshot (OHLCV + news) and save it to
    SNAPSHOT_DIR.

    The snapshot is a human-readable audit trail and also the MongoDB news
    source (Stage 4 reads it back and upserts into Mongo).

    Returns a dict: {'snapshot_path': str}
    """
    logger.info("[Stage 3/5] Building daily snapshot...")
    snapshot = build_daily_snapshot()
    path = save_snapshot(snapshot)
    logger.info("[Stage 3/5] Complete — saved %s", path.name)
    return {"snapshot_path": str(path)}


def stage_load_to_db(raw_csv_dir: Path | None = None,
                     snapshot_dir: Path | None = None) -> StageResult:
    """
    Stage 4: Bulk-load today's raw CSVs into TimescaleDB (ohlcv table) and
    today's snapshot JSON into MongoDB (news_articles collection).

    Uses the same load_to_db functions that `python main.py load-db` calls,
    so there is no duplicated logic — the pipeline just automates the
    previously manual command.

    Returns a dict: {'ohlcv_rows': int, 'news_articles': int}
    """
    raw_csv_dir = raw_csv_dir or RAW_DATA_DIR
    snapshot_dir = snapshot_dir or SNAPSHOT_DIR

    logger.info("[Stage 4/5] Loading data into databases...")

    # OHLCV → TimescaleDB
    per_symbol = load_ohlcv_from_csv_dir(str(raw_csv_dir))
    ohlcv_rows = sum(per_symbol.values())

    # News snapshot → MongoDB (pick the most-recently modified snapshot file)
    news_articles = 0
    snap_files = sorted(snapshot_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if snap_files:
        latest_snap = snap_files[-1]
        news_articles = load_news_from_snapshot(latest_snap)
    else:
        logger.warning("[Stage 4/5] No snapshot files found in %s", snapshot_dir)

    logger.info("[Stage 4/5] Complete — ohlcv_rows=%d news_articles=%d",
                ohlcv_rows, news_articles)
    return {"ohlcv_rows": ohlcv_rows, "news_articles": news_articles}


def stage_fetch_fundamentals() -> StageResult:
    """
    Stage 5: Fetch yfinance fundamental metrics for all NIFTY 50 tickers
    and upsert them into the fundamentals table.

    This stage is the most network-intensive (1.2 s × 50 tickers ≈ 60 s).
    It runs last so an OHLCV / news failure does not block the fundamentals
    update — fundamentals change slowly (quarterly) and are valuable to have
    even if intraday data is stale.

    Returns a dict: {'rows_upserted': int}
    """
    logger.info("[Stage 5/5] Fetching fundamental metrics...")
    upserted = fetch_and_store_fundamentals()
    logger.info("[Stage 5/5] Complete — %d rows upserted", upserted)
    return {"rows_upserted": upserted}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# Ordered list of (stage_name, function_name).
# PIPELINE_STAGES from settings.py controls which names are enabled — this
# lets you toggle individual stages in .env without touching source code.
# Using function names resolved via globals() ensures mock patches in tests
# dynamically resolve to the mocked callable.
_ALL_STAGES: list[tuple[str, str]] = [
    ("download_ohlcv",      "stage_download_ohlcv"),
    ("compute_indicators",  "stage_compute_indicators"),
    ("build_snapshot",      "stage_build_snapshot"),
    ("load_to_db",          "stage_load_to_db"),
    ("fetch_fundamentals",  "stage_fetch_fundamentals"),
]


def run_full_pipeline(
    enabled_stages: list[str] | None = None,
) -> dict[str, StageResult | str]:
    """
    Execute every enabled pipeline stage in sequence.

    Args:
        enabled_stages: Optional override list of stage names to run.
                        Defaults to PIPELINE_STAGES from settings.py.
                        Pass an explicit list to run a subset (e.g. in tests).

    Returns:
        A dict mapping stage_name → its StageResult dict (on success) or
        an error string (on failure).  Always returns a result for every
        enabled stage so callers can report what failed without crashing.
    """
    enabled = enabled_stages if enabled_stages is not None else PIPELINE_STAGES
    run_summary: dict[str, StageResult | str] = {}

    start_wall = time.monotonic()
    logger.info("=" * 60)
    logger.info("Pipeline run started at %s", datetime.now().isoformat())
    logger.info("Enabled stages: %s", enabled)
    logger.info("=" * 60)

    for stage_name, fn_name in _ALL_STAGES:
        if stage_name not in enabled:
            logger.debug("Skipping disabled stage: %s", stage_name)
            continue

        stage_fn = globals().get(fn_name)
        if stage_fn is None:
            logger.error("Stage function %s not found in module", fn_name)
            continue

        stage_start = time.monotonic()
        try:
            result = stage_fn()
            run_summary[stage_name] = result
        except Exception as exc:
            # Log the full traceback but do NOT re-raise — the next stage
            # should still have a chance to run.
            logger.exception("[%s] Stage failed: %s", stage_name, exc)
            run_summary[stage_name] = f"ERROR: {exc}"
        finally:
            elapsed = time.monotonic() - stage_start
            logger.info("[%s] elapsed=%.1fs", stage_name, elapsed)

    total_elapsed = time.monotonic() - start_wall
    logger.info("=" * 60)
    logger.info("Pipeline run complete in %.1fs", total_elapsed)
    logger.info("Summary: %s", run_summary)
    logger.info("=" * 60)

    return run_summary


if __name__ == "__main__":
    run_full_pipeline()
