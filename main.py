"""
main.py

Orchestrates the full Step 1.1 pipeline: download -> compute -> summarize.
Also exposes database and pipeline sub-commands:

    python main.py                   — run the default download + compute pipeline
    python main.py load-db           — bulk-load raw CSVs + news snapshot into DB
    python main.py init-db           — ensure MongoDB indexes exist (safe to re-run)
    python main.py load-fundamentals — fetch yfinance fundamentals for NIFTY 50 and upsert
    python main.py run-pipeline      — execute all pipeline stages once (Step 1.4)
    python main.py start-scheduler   — run the cron scheduler in the foreground (Step 1.4)
    python main.py start-scheduler --once — run pipeline once then exit (Step 1.4)
    python main.py score-news        — bulk-score unscored Mongo news articles (Step 2.1)
    python main.py compute-sentiment — aggregate daily recency-weighted sentiment (Step 2.1)
"""

import sys

from src.data_ingestion.download_nifty50 import download_all
from src.analytics.compute_indicators import run as compute_indicators_run
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Default locations — kept in sync with config/settings.py path conventions.
_RAW_CSV_DIR   = "data/raw"
_SNAPSHOT_DIR  = "data/snapshots"


def cmd_default():
    """Download OHLCV data from yfinance and compute technical indicators."""
    logger.info("########## NIFTY 50 Data Explorer — Step 1.1 ##########")

    logger.info("Stage 1/2: downloading raw OHLCV data...")
    results = download_all()
    succeeded = sum(1 for v in results.values() if v > 0)

    if succeeded == 0:
        logger.error("All downloads failed. Check network access and yfinance status. Aborting.")
        return

    logger.info(f"Stage 1/2 complete: {succeeded}/{len(results)} tickers downloaded.")

    logger.info("Stage 2/2: computing indicators and building summary outputs...")
    compute_indicators_run()

    logger.info("########## Pipeline finished ##########")


def cmd_load_db():
    """Bulk-load raw OHLCV CSVs and news snapshots into TimescaleDB and MongoDB."""
    import glob
    from pathlib import Path

    from src.data_ingestion.load_to_db import load_ohlcv_from_csv_dir, load_news_from_snapshot

    logger.info("########## load-db: bulk-loading disk data into databases ##########")

    # --- Stage 1: OHLCV CSVs → TimescaleDB ---
    logger.info("Stage 1/2: loading OHLCV CSVs from %s ...", _RAW_CSV_DIR)
    per_symbol = load_ohlcv_from_csv_dir(_RAW_CSV_DIR)
    total_inserted = sum(per_symbol.values())
    logger.info(
        "Stage 1/2 complete: %d symbols, %d new rows inserted into ohlcv",
        len(per_symbol),
        total_inserted,
    )

    # --- Stage 2: news snapshots → MongoDB ---
    logger.info("Stage 2/2: loading news snapshots from %s ...", _SNAPSHOT_DIR)
    snapshot_files = sorted(Path(_SNAPSHOT_DIR).glob("*.json"))
    if not snapshot_files:
        logger.warning("No snapshot JSON files found in %s — skipping news load", _SNAPSHOT_DIR)
    else:
        total_news = 0
        for snap_file in snapshot_files:
            n = load_news_from_snapshot(snap_file)
            total_news += n
        logger.info("Stage 2/2 complete: %d new news articles inserted", total_news)

    logger.info("########## load-db finished ##########")


def cmd_init_db():
    """Ensure all required MongoDB indexes exist (idempotent)."""
    from src.data_ingestion.load_to_db import init_mongo_indexes

    logger.info("########## init-db: ensuring database indexes ##########")
    init_mongo_indexes()
    logger.info("########## init-db finished ##########")


def cmd_load_fundamentals():
    """Fetch yfinance fundamental metrics for all NIFTY 50 tickers and upsert into DB."""
    from src.data_ingestion.fetch_fundamentals import fetch_and_store_fundamentals

    logger.info("########## load-fundamentals: fetching fundamental metrics ##########")
    upserted = fetch_and_store_fundamentals()
    logger.info("########## load-fundamentals finished — %d rows upserted ##########", upserted)


def cmd_run_pipeline():
    """
    Step 1.4: execute all pipeline stages once and exit.

    Useful for manual runs or one-off cron invocations outside APScheduler.
    Example crontab line (runs at 06:30 IST every weekday):
        30 1 * * 1-5  /path/to/.venv/bin/python /path/to/main.py run-pipeline
    """
    from src.pipeline.pipeline_runner import run_full_pipeline

    logger.info("########## run-pipeline: single pipeline execution ##########")
    summary = run_full_pipeline()
    errors = [k for k, v in summary.items() if isinstance(v, str) and v.startswith("ERROR")]
    if errors:
        logger.error("Pipeline finished with errors in stages: %s", errors)
    else:
        logger.info("########## run-pipeline finished — all stages OK ##########")


def cmd_start_scheduler():
    """
    Step 1.4: start the APScheduler cron daemon.  Runs in the foreground.
    Pass --once to execute immediately and exit (useful for testing the
    scheduler wiring without waiting for the cron trigger).
    """
    import sys
    from src.pipeline.scheduler import start

    run_once = "--once" in sys.argv
    logger.info("########## start-scheduler (run_once=%s) ##########", run_once)
    start(run_once=run_once)


def cmd_score_news():
    """Step 2.1: bulk-score unscored MongoDB news articles with VADER and/or FinBERT."""
    from src.nlp.score_news import main as score_news_main

    logger.info("########## score-news: bulk sentiment scoring ##########")
    score_news_main(sys.argv[2:], prog="python main.py score-news")
    logger.info("########## score-news finished ##########")


def cmd_compute_sentiment():
    """Step 2.1: compute recency-weighted daily sentiment per symbol and upsert into TimescaleDB."""
    from src.nlp.aggregate import main as aggregate_main

    logger.info("########## compute-sentiment: daily sentiment aggregation ##########")
    aggregate_main(sys.argv[2:], prog="python main.py compute-sentiment")
    logger.info("########## compute-sentiment finished ##########")


_COMMANDS = {
    "load-db":           cmd_load_db,
    "init-db":           cmd_init_db,
    "load-fundamentals": cmd_load_fundamentals,
    "run-pipeline":      cmd_run_pipeline,
    "start-scheduler":   cmd_start_scheduler,
    "score-news":        cmd_score_news,
    "compute-sentiment": cmd_compute_sentiment,
}


def main():
    if len(sys.argv) > 1:
        cmd_name = sys.argv[1]
        if cmd_name in _COMMANDS:
            _COMMANDS[cmd_name]()
        else:
            logger.error(
                "Unknown command '%s'. Available: %s",
                cmd_name,
                ", ".join(_COMMANDS),
            )
            sys.exit(1)
    else:
        cmd_default()


if __name__ == "__main__":
    main()
