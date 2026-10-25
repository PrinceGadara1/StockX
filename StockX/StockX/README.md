# NIFTY 50 AI Platform — Phase 1, Steps 1.1 & 1.2

**Mini-Project 1.1: NIFTY 50 Data Explorer**
**Mini-Project 1.2: Live News + Price Collector**

This is the first two buildable pieces of the larger NSE/BSE AI platform
roadmap. Step 1.1 downloads 5 years of daily OHLCV for all 50 NIFTY
stocks and computes core technical/statistical features. Step 1.2 adds a
reusable single-symbol price fetcher, an RSS news scraper with ticker
mention extraction, and merges both into a unified daily JSON snapshot.

## Project Structure

```
nifty50-ai-platform/
├── README.md
├── requirements.txt
├── .env.example              # copy to .env, fill in real values (none needed yet, but set up the habit)
├── .gitignore
├── config/
│   └── settings.py           # tickers, paths, RSS feeds, ticker whitelist — single source of truth
├── data/
│   ├── raw/                  # one CSV per stock, raw from yfinance (Step 1.1)
│   ├── processed/            # reserved for Step 1.3+ cleaned/merged data
│   ├── summary/              # summary_metrics.csv + sharpe_ranking.csv (Step 1.1)
│   └── snapshots/            # daily OHLCV+news JSON snapshots (Step 1.2)
├── logs/                     # rotating log files, one per run
├── src/
│   ├── data_ingestion/
│   │   ├── download_nifty50.py   # Step 1.1: batch-pull OHLCV via yfinance
│   │   ├── stock_fetcher.py      # Step 1.2: StockDataFetcher — any single symbol, on demand
│   │   ├── news_scraper.py       # Step 1.2: NewsScraper — RSS parsing, dedup, IST normalization
│   │   ├── ticker_matcher.py     # Step 1.2: regex company-name -> ticker extractor (stretch goal)
│   │   └── snapshot_builder.py   # Step 1.2: merges OHLCV + news into one JSON snapshot
│   ├── analytics/
│   │   └── compute_indicators.py # Step 1.1: SMA/returns/volatility/correlation/Sharpe
│   └── utils/
│       └── logger.py             # shared logging config — no print() anywhere
├── tests/
│   ├── test_compute_indicators.py  # Step 1.1 sanity checks (synthetic data, no network)
│   └── test_news_pipeline.py       # Step 1.2 sanity checks (synthetic data, no network)
└── main.py                   # orchestrates Step 1.1: download → compute → summarize
```

## Why this layout

- **config/settings.py** is the *only* place tickers, paths, and constants live.
  Every script imports from here instead of hardcoding values — when you add
  Step 1.2 (news scraping), it slots into the same config file.
- **src/** is organized by *pipeline stage*, not by file type. This mirrors how
  the real platform will grow: ingestion → processing → analytics → (later)
  modeling.
- **logs/** + the `logging` module (never `print()`) means you can run this
  unattended later and still diagnose failures from log files alone — this is
  the habit the roadmap explicitly calls out under "Common Mistakes."
- **tests/** uses synthetic data on purpose. yfinance depends on network +
  Yahoo's API being up; your *calculation logic* (SMA, returns, volatility,
  correlation, Sharpe) should be verifiable independently of that.

## Setup

```bash
cd nifty50-ai-platform
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # not strictly needed yet, but start the habit
```

## Run

```bash
# Step 1: download raw data (takes a few minutes — 50 tickers, rate-limited)
python -m src.data_ingestion.download_nifty50

# Step 2: compute indicators + summary CSV + correlation matrix + Sharpe ranking
python -m src.analytics.compute_indicators

# Or run both in sequence:
python main.py
```

Outputs land in `data/summary/`:
- `summary_metrics.csv` — latest SMA20/50/200, daily return, 30-day rolling
  volatility, per stock
- `correlation_matrix.csv` — 50x50 correlation of daily returns
- `sharpe_ranking.csv` — stretch goal: stocks ranked by Sharpe ratio (7% risk-free rate)

## Run — Step 1.2 (News + Price Collector)

```bash
# Test a single stock fetch
python -m src.data_ingestion.stock_fetcher

# Test RSS news parsing (fetches + dedups all configured feeds)
python -m src.data_ingestion.news_scraper

# See the ticker-mention extractor in action against sample text
python -m src.data_ingestion.ticker_matcher

# Build the full merged daily snapshot (OHLCV + news per stock -> JSON)
python -m src.data_ingestion.snapshot_builder
```

Output lands in `data/snapshots/snapshot_YYYYMMDD.json` — one entry per
stock, each containing its latest OHLCV bar and every news article that
mentions it.

**A note on RSS feed URLs**: financial news sites restructure their RSS
endpoints periodically. The URLs in `config/settings.py` (`RSS_FEEDS`) are
a starting point — if `news_scraper.py` returns zero articles from a
source, that source's RSS URL is the first thing to check/replace.


## A note on testing

I could not execute network-dependent code (yfinance, RSS feeds) in this
environment — its network access is restricted to a small allowlist of
package registries, not finance/news APIs. What I *did* verify:

- `compute_indicators.py` (Step 1.1): full end-to-end run against
  synthetic OHLCV data, plus 8 passing unit tests
  (`tests/test_compute_indicators.py`).
- `ticker_matcher.py` and `NewsScraper.deduplicate()` (Step 1.2): 10
  passing unit tests (`tests/test_news_pipeline.py`), including the
  tricky disambiguation case — confirming "switch" does NOT falsely
  match "ITC" even though "itc" is literally a substring of "switch."

Run `download_nifty50.py`, `stock_fetcher.py`, and `news_scraper.py`
yourself first — if yfinance's schema or any RSS feed URL has shifted
since this was written, those are the first places to check.
