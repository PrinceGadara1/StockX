"""
config/settings.py

Single source of truth for paths, tickers, and constants used across the
pipeline. Every other script imports from here instead of hardcoding values.
"""

from pathlib import Path
import os
from typing import Iterable

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present.
# override=False guarantees that real environment variables set in the shell
# or deployment environment always take precedence over values defined in .env.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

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
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ---------------------------------------------------------------------------
# Step 1.3 & 1.4 — Database connections & Secrets
#
# Read from environment variables. Host defaults match docker-compose host
# port mappings (PostgreSQL/TimescaleDB on 5433, MongoDB on 27018, Redis on 6379).
# Inside containers, override via env vars (e.g. POSTGRES_HOST=timescaledb,
# POSTGRES_PORT=5432, MONGO_URI=mongodb://...mongo:27017, REDIS_HOST=redis).
# ---------------------------------------------------------------------------

# PostgreSQL / TimescaleDB
# Inside Docker containers, TIMESCALE_HOST=timescaledb and TIMESCALE_PORT=5432
# override the host-side defaults (localhost:5433).
TIMESCALE_HOST    = os.getenv("TIMESCALE_HOST") or os.getenv("POSTGRES_HOST", "localhost")
TIMESCALE_PORT    = int(os.getenv("TIMESCALE_PORT") or os.getenv("POSTGRES_PORT", "5433"))
POSTGRES_HOST     = TIMESCALE_HOST
POSTGRES_PORT     = TIMESCALE_PORT
POSTGRES_DB       = os.getenv("POSTGRES_DB", "stockx")
POSTGRES_USER     = os.getenv("POSTGRES_USER", "stockx_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "changeme")

# MongoDB
# Inside Docker containers, MONGO_HOST=mongo and MONGO_PORT=27017 rewrite the
# host:port in MONGO_URI so credentials from .env stay intact without hitting localhost:27018.
MONGO_HOST = os.getenv("MONGO_HOST", "")
MONGO_PORT = os.getenv("MONGO_PORT", "")
_raw_mongo_uri = os.getenv("MONGO_URI", "mongodb://stockx_user:changeme@localhost:27018")
if MONGO_HOST:
    from urllib.parse import urlparse, urlunparse

    _parsed_mongo = urlparse(_raw_mongo_uri)
    _mongo_auth = (
        f"{_parsed_mongo.username}:{_parsed_mongo.password}@"
        if _parsed_mongo.username
        else ""
    )
    _mongo_port = (
        f":{MONGO_PORT}"
        if MONGO_PORT
        else (f":{_parsed_mongo.port}" if _parsed_mongo.port else "")
    )
    MONGO_URI = urlunparse(
        _parsed_mongo._replace(netloc=f"{_mongo_auth}{MONGO_HOST}{_mongo_port}")
    )
else:
    MONGO_URI = _raw_mongo_uri
MONGO_DB  = os.getenv("MONGO_DB", "stockx")

# Redis
REDIS_HOST     = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT     = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB       = int(os.getenv("REDIS_DB", "0"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "changeme")

# Cache TTLs (seconds) — used by RedisCache
# The roadmap's 60s/30s TTLs would expire right after market close and are kept
# for the live DAG (nse_live_quotes). The end-of-day DAG uses REDIS_EOD_TTL (18h).
PRICE_TTL_SECONDS = int(os.getenv("PRICE_TTL_SECONDS", "60"))
INDEX_TTL_SECONDS = int(os.getenv("INDEX_TTL_SECONDS", "30"))
REDIS_EOD_TTL     = int(os.getenv("REDIS_EOD_TTL", str(18 * 3600)))  # 18 hours

# ---------------------------------------------------------------------------
# Data Quality & Validation (Step 1.4)
# ---------------------------------------------------------------------------
MIN_SYMBOL_COVERAGE = float(os.getenv("MIN_SYMBOL_COVERAGE", "0.9"))

# ---------------------------------------------------------------------------
# Notifications & Alerting Secrets (Telegram, SMTP Email, Console)
# ---------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID", "")

SMTP_HOST     = os.getenv("SMTP_HOST", "localhost")
SMTP_PORT     = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER     = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_ALERT_TO = os.getenv("SMTP_ALERT_TO", "")

_DEFAULT_ALERT_CHANNELS = "telegram,email,console"
ALERT_CHANNELS: list[str] = [
    ch.strip() for ch in os.getenv("ALERT_CHANNELS", _DEFAULT_ALERT_CHANNELS).split(",") if ch.strip()
]


def require_secrets(names: Iterable[str] | str) -> None:
    """
    Validate that required secret/environment variables are present and non-empty.

    This helper is intentionally NOT called at import time so that development,
    offline tests, and components not using alerts can load settings without
    requiring production credentials. Call this explicitly inside components
    that require specific secrets before using them.

    Args:
        names: List or iterable of environment variable names to validate.

    Raises:
        ValueError: If one or more variables are missing or empty, naming
                    all missing variables in the error message.
    """
    if isinstance(names, str):
        names = [names]

    missing = [name for name in names if not os.getenv(name, "").strip()]
    if missing:
        raise ValueError(
            f"Missing required secrets: {', '.join(missing)}"
        )


# ---------------------------------------------------------------------------
# Step 1.4 — Automated Pipeline Scheduler
#
# SCHEDULER_CRON_EXPRESSION uses standard 5-field cron syntax (minute hour
# day-of-month month day-of-week).  Default "30 6 * * 1-5" = 06:30 IST on
# weekdays — before NSE opens at 09:15 so fresh data is ready for analysts.
# Change only in .env; do not hardcode market timings in source files.
#
# PIPELINE_STAGES controls which stages run on each trigger.  Remove a name
# to disable that stage without touching code.
# ---------------------------------------------------------------------------
SCHEDULER_CRON_EXPRESSION    = os.getenv("SCHEDULER_CRON", "30 6 * * 1-5")
SCHEDULER_TIMEZONE           = os.getenv("SCHEDULER_TIMEZONE", "Asia/Kolkata")
SCHEDULER_MISFIRE_GRACE_SECONDS = int(os.getenv("SCHEDULER_MISFIRE_GRACE", "3600"))

_DEFAULT_STAGES = "download_ohlcv,compute_indicators,build_snapshot,load_to_db,fetch_fundamentals"
PIPELINE_STAGES: list[str] = os.getenv("PIPELINE_STAGES", _DEFAULT_STAGES).split(",")


def get_sqlalchemy_url() -> str:
    """
    Build a SQLAlchemy database URL from the individual settings above.

    Returns a postgresql+psycopg2:// URL so callers never have to
    construct connection strings themselves — changing any credential
    only requires editing .env, not hunting through source files.
    """
    return (
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )


# ---------------------------------------------------------------------------
# Step 2.1 — NLP & Sentiment Analysis
# ---------------------------------------------------------------------------
# Do not mkdir HF_CACHE_DIR on import so Airflow / non-ML processes never fail on read-only paths.
HF_CACHE_DIR = Path(os.getenv("HF_CACHE_DIR", str(PROJECT_ROOT / "models" / "hf_cache")))
FINBERT_MODEL = os.getenv("FINBERT_MODEL", "ProsusAI/finbert")
NLP_BATCH_SIZE = int(os.getenv("NLP_BATCH_SIZE", "32"))
NLP_MAX_LENGTH = int(os.getenv("NLP_MAX_LENGTH", "128"))
NLP_DEVICE = os.getenv("NLP_DEVICE", "auto")
SENTIMENT_HALF_LIFE_HOURS = float(os.getenv("SENTIMENT_HALF_LIFE_HOURS", "6"))
SENTIMENT_LOOKBACK_HOURS = int(os.getenv("SENTIMENT_LOOKBACK_HOURS", "48"))
SENTIMENT_AS_OF_TIME = os.getenv("SENTIMENT_AS_OF_TIME", "15:30")
