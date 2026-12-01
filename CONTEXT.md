# StockX — Project Context (read this first)

## Project
NSE/BSE AI Stock Analysis Platform. Phase 1 (multi-DB storage + Airflow pipeline) is DONE; now in Phase 2, Step 2.1 (NLP & sentiment analysis).

## Rules for any AI working here
- Read this file first. Open ONLY files named in the task.
- `config/settings.py` is the single source of truth — all constants, URLs, credentials live there (secrets come from `.env` via python-dotenv; real env vars override `.env`).
- Use `src/utils/logger.py` for all logging. `print()` is allowed ONLY inside `if __name__ == "__main__":` demo blocks.
- Follow the style already in each file (same comment headers, same import order).
- Edit existing files minimally (never rewrite wholesale) and list exactly what changed.
- Create only the files named in the task. No extra docs or plan files (the only docs/scripts allowed are the ones a task names).
- Keep explanations to a short "What to understand" note (max 8 lines).
- Every session ends with: exact commands for me to run + 2 "break it" experiments with the expected failure.
- If a session prompt's column/field names differ from "Data contracts" below, THIS FILE WINS.

## Stack
| Store / Service | Image | Purpose |
|---|---|---|
| PostgreSQL + TimescaleDB | timescale/timescaledb:latest-pg16 | OHLCV hypertable, fundamentals, technical_indicators, daily_sentiment |
| MongoDB | mongo:7 | news_articles (unstructured) |
| Redis | redis:7-alpine | Cache only — never primary storage |
| airflow-db | postgres:16 | Airflow metadata only; NO host port; never mixed with Timescale |
| Airflow | pinned apache/airflow 3.x | LocalExecutor (no Celery); api-server on host port 8080; scheduler + dag-processor |

SQLAlchemy (connection pool) is the Python interface to TimescaleDB. Alembic handles all schema migrations.

## Networking: host vs container
- Host ports: TimescaleDB = `localhost:5433`, MongoDB = `localhost:27018`, Redis = `localhost:6379`, Airflow UI = `localhost:8080`.
- Inside Docker (Airflow containers): use SERVICE NAMES and INTERNAL ports (Timescale `5432`, Mongo `27017`, Redis `6379`; confirm service names in `docker-compose.yml`). Never `5433`/`27018`. `airflow-db` has NO host port.
- Same code, different env vars only — no code changes between host and container.

## Schema / Data contracts
- **ohlcv**: `(symbol TEXT, timestamp TIMESTAMPTZ, open, high, low, close, volume, vwap NUMERIC)` — PK `(symbol, timestamp)`, hypertable on `timestamp`. Daily bars; validators compare bar date (IST) with `ds`.
- **fundamentals**: `(symbol TEXT PK, pe_ratio, pb_ratio, market_cap, roe, debt_equity NUMERIC, updated_at TIMESTAMPTZ)`.
- **technical_indicators**: `(symbol TEXT, timestamp TIMESTAMPTZ, sma_20, sma_50, sma_200, rsi_14, macd, macd_signal, macd_hist, bb_upper, bb_middle, bb_lower NUMERIC)` — PK `(symbol, timestamp)`.
- **MongoDB news_articles**: unique index on `url`; fields: `ticker[]`, `headline`, `summary`, `published_ist`, `source`, `url`, `sentiment` (null until Step 2.1).
- **Redis keys**: `price:{SYMBOL}` TTL=60s, `index:NIFTY50` TTL=30s (live); daily EOD DAG uses `settings.REDIS_EOD_TTL` (default 18h).

## Pipeline design rules
- Every pipeline function takes `ds: str` ("YYYY-MM-DD"). Never `datetime.now()` / `today()`. In Airflow, `ds` comes only from context.
- Idempotent: rerunning the same `ds` gives the same result with no duplicates (UPSERT on PKs, unique `url` in Mongo, staging files overwritten).
- Tasks hand off FILE PATHS (`data/staging/{ds}/ohlcv.parquet`, `fundamentals.parquet`, `news.json`, `indicators.parquet`), never DataFrames.
- Validators return `ValidationResult` and never raise; `raise_if_failed()` raises `DataQualityError`. Validate BEFORE storing.
- `notify()` (Telegram/email/console) must NEVER raise.
- Indicators: no look-ahead bias; ~60 trading days of history before `ds` only. NSE holidays live in `config/nse_holidays.py`.

## Phase 1 - DONE
- **DB & Storage**: `src/database/postgres.py` (SQLAlchemy + QueuePool), `src/storage/timescale.py` (`TimescaleStore`), `src/database/data_store.py` (`DataStore` facade over Timescale, Mongo, Redis), Alembic migrations (`0001_core_schema.py`, `0002_continuous_aggregates.py`), `sql/mastery_query.sql`.
- **Ingestion & Analytics**: `src/data_ingestion/` (`stock_fetcher`, `news_scraper`, `ticker_matcher`, `load_to_db`, `fetch_fundamentals`), `src/analytics/indicators.py` (`sma_20/50`, `rsi_14`, `macd`, `bollinger`).
- **Pipeline, Quality & Alerts**: `src/quality/validators.py`, `src/alerts/notifier.py`, `src/pipeline/` (`extract.py`, `load.py`, plus legacy `pipeline_runner.py` and `scheduler.py` kept until explicitly removed), `config/nse_holidays.py`.
- **Airflow & Ops**: `dags/nse_daily_pipeline.py` (DAG id `nse_daily_pipeline`, schedule `15 16 * * 1-5` Asia/Kolkata, `catchup=False`, `max_active_runs=1`, `retries=2`; `check_trading_day -> fetch_* -> compute_indicators -> store -> update_redis`, `on_failure_callback` alerts), `docker-compose.yml`, `docker/airflow/Dockerfile`, `scripts/stack_health.sh`, `docs/PIPELINE_RUNBOOK.md`.
- **Staging layout**: `data/staging/{ds}/{ohlcv.parquet,fundamentals.parquet,news.json,indicators.parquet}`.

## Phase 2 rules
- ML deps only in requirements-ml.txt. Model-loading tests are @pytest.mark.slow. Models cache to settings.HF_CACHE_DIR.
- No look-ahead: a feature for day ds may only use information available at ds 15:30 IST.

## Phase 2 data contracts
- Mongo news_articles.sentiment (currently null) becomes an object: {vader: {compound, pos, neu, neg, scored_at}, finbert: {label, p_positive, p_neutral, p_negative, score, model, scored_at}}. FinBERT score = p_positive - p_negative. NOTE: $set on "sentiment.vader" FAILS while sentiment is null; normalise null to {} first.
- TimescaleDB table daily_sentiment: (symbol TEXT, trade_date DATE, finbert_score NUMERIC, vader_score NUMERIC, n_articles INT, computed_at TIMESTAMPTZ), PK (symbol, trade_date). One row per symbol per day that has news; no row when there are no articles (never fabricate 0).
- Recency weight = 0.5 ** (age_hours / SENTIMENT_HALF_LIFE_HOURS), age measured from as_of = ds at 15:30 IST; only articles published <= as_of and within SENTIMENT_LOOKBACK_HOURS count. news.ticker is an array: one article contributes to every ticker it lists.

## Step 2.1 checklist
- [x] 2.1-S0 setup + CONTEXT refresh
- [x] 2.1-S1 VADER baseline -> Mongo
- [ ] 2.1-S2 FinBERT scorer + batching benchmark
- [ ] 2.1-S3 bulk scoring runner (python main.py score-news)
- [ ] 2.1-S4 50-example labelling + VADER vs FinBERT evaluation
- [ ] 2.1-S5 daily_sentiment migration + recency-weighted aggregation
- [ ] 2.1-S6 sentiment vs price plot
