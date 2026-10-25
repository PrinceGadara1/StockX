"""
config/settings.py

Single source of truth for paths, tickers, and constants used across the
pipeline. Every other script imports from here instead of hardcoding values.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SUMMARY_DATA_DIR = DATA_DIR / "summary"
SNAPSHOT_DIR = DATA_DIR / "snapshots"        # Step 1.2: daily OHLCV+news JSON snapshots
LOG_DIR = PROJECT_ROOT / "logs"

for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, SUMMARY_DATA_DIR, SNAPSHOT_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# NIFTY 50 tickers (yfinance format: NSE symbol + ".NS")
#
# NOTE: index composition changes over time (the roadmap explicitly flags
# survivorship bias as a limitation). This list reflects a recent NIFTY 50
# composition as of writing — verify against the live NSE list before
# relying on it for anything beyond learning/building.
# ---------------------------------------------------------------------------
NIFTY_50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS",
    "AXISBANK.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BPCL.NS", "BHARTIARTL.NS", "BRITANNIA.NS", "CIPLA.NS",
    "COALINDIA.NS", "DIVISLAB.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS",
    "ITC.NS", "INDUSINDBK.NS", "INFY.NS", "JSWSTEEL.NS",
    "KOTAKBANK.NS", "LTIM.NS", "LT.NS", "M&M.NS",
    "MARUTI.NS", "NTPC.NS", "NESTLEIND.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TATAMOTORS.NS",
    "TATASTEEL.NS", "TECHM.NS", "TITAN.NS", "ULTRACEMCO.NS",
    "UPL.NS", "WIPRO.NS",
]

# ---------------------------------------------------------------------------
# Download parameters
# ---------------------------------------------------------------------------
HISTORY_PERIOD = "5y"          # 5 years of daily data, per the mini-project spec
HISTORY_INTERVAL = "1d"
DOWNLOAD_RETRY_ATTEMPTS = 3
DOWNLOAD_RETRY_DELAY_SECONDS = 5

# ---------------------------------------------------------------------------
# Analytics parameters
# ---------------------------------------------------------------------------
SMA_WINDOWS = [20, 50, 200]
ROLLING_VOLATILITY_WINDOW = 30
TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE_ANNUAL = 0.07   # current Indian government bond rate, per roadmap

# ---------------------------------------------------------------------------
# Step 1.2 — News scraping
#
# NOTE: RSS feed URLs change over time and sites occasionally restructure.
# Verify these resolve before relying on them; treat this list as a
# starting point, not a guarantee.
# ---------------------------------------------------------------------------
RSS_FEEDS = [    ## RSS=Really Simple Syndication= web technology that automatically delivers updates from 
                 ## your favorite websites, blogs, or podcasts into one centralized inbox. 
    {
        "source": "Moneycontrol",
        "url": "https://www.moneycontrol.com/rss/MCtopnews.xml",
    },
    {
        "source": "ET Markets",
        "url": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    },
    {
        "source": "Business Standard",
        "url": "https://www.business-standard.com/rss/markets-106.rss",
    },
]

NEWS_RETRY_ATTEMPTS = 4
NEWS_RETRY_BASE_DELAY_SECONDS = 1   # exponential backoff: 1s, 2s, 4s, 8s
NEWS_REQUEST_TIMEOUT_SECONDS = 10

# Minimal company-name -> ticker whitelist for the regex-based ticker-mention
# extractor (stretch goal). News text says "Reliance Industries", not
# "RELIANCE.NS" — this maps common name variants to the correct ticker.
# Deliberately partial (NIFTY 50 only, common variants only) — expand as
# you encounter real article text that doesn't match.
COMPANY_NAME_TO_TICKER = {
    "reliance industries": "RELIANCE", "reliance": "RELIANCE",
    "tata consultancy services": "TCS", "tcs": "TCS",
    "hdfc bank": "HDFCBANK",
    "infosys": "INFY",
    "icici bank": "ICICIBANK",
    "itc": "ITC",
    "state bank of india": "SBIN", "sbi": "SBIN",
    "bharti airtel": "BHARTIARTL", "airtel": "BHARTIARTL",
    "kotak mahindra bank": "KOTAKBANK", "kotak bank": "KOTAKBANK",
    "larsen & toubro": "LT", "larsen and toubro": "LT", "l&t": "LT",
    "axis bank": "AXISBANK",
    "asian paints": "ASIANPAINT",
    "maruti suzuki": "MARUTI", "maruti": "MARUTI",
    "sun pharma": "SUNPHARMA", "sun pharmaceutical": "SUNPHARMA",
    "wipro": "WIPRO",
    "hcl technologies": "HCLTECH", "hcltech": "HCLTECH",
    "ultratech cement": "ULTRACEMCO",
    "titan company": "TITAN", "titan": "TITAN",
    "bajaj finance": "BAJFINANCE",
    "tata motors": "TATAMOTORS",
    "tata steel": "TATASTEEL",
    "ntpc": "NTPC",
    "power grid corporation": "POWERGRID", "power grid": "POWERGRID",
    "adani enterprises": "ADANIENT",
    "adani ports": "ADANIPORTS",
    "coal india": "COALINDIA",
    "hindustan unilever": "HINDUNILVR", "hul": "HINDUNILVR",
    "nestle india": "NESTLEIND", "nestle": "NESTLEIND",
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "INFO"
