"""
main.py

Orchestrates the full Step 1.1 pipeline: download -> compute -> summarize.

Run:
    python main.py
"""

from src.data_ingestion.download_nifty50 import download_all
from src.analytics.compute_indicators import run as compute_indicators_run
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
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


if __name__ == "__main__":
    main()
