# StockX — Project Context (read this first)

## Project
NSE/BSE AI Stock Analysis Platform.
- Step 1.3 (multi-database storage layer) is built.
- Step 1.4 = Automated Data Pipelines (last step of Phase 1): Airflow DAG, docker-compose stack, data quality validation, alerts.

## Rules for any AI working here
- Read this file first. Open ONLY files named in the task.
- `config/settings.py` is the single source of truth — all constants, URLs, credentials live there (secrets come from `.env` via python-dotenv; real env vars override `.env`).
- Use `src/utils/logger.py` for all logging. `print()` is allowed ONLY inside `if __name__ == "__main__":` demo blocks.
- Follow the style already in each file (same comment headers, same import order).
- Edit existing files minimally (never rewrite wholesale) and list exactly what changed.
- Create only the files named in the task. No extra docs or plan files (the only docs/scripts allowed are the ones a task names, e.g. 1.4-S8).
- Keep explanations to a short "What to understand" note (max 8 lines).
- Every session ends with: exact commands for me to run + 2 "break it" experiments with the expected failure.
- If a session prompt's column/field names differ from "Data contracts" below, THIS FILE WINS.

## Stack
| Store / Service | Image | Purpose |
|---|---|---|
| PostgreSQL + TimescaleDB | timescale/timescaledb:latest-pg16 | OHLCV hypertable, fundamentals, technical_indicators |
| MongoDB | mongo:7 | news_articles (unstructured) |
| Redis | redis:7-alpine | Cache only — never primary storage |
| airflow-db (1.4-S6) | postgres:16 | Airflow metadata only; NO host port; never mixed with Timescale |
| Airflow (1.4-S6) | pinned apache/airflow 3.x | LocalExecutor (no Celery); api-server on host port 8080; scheduler + dag-processor |

SQLAlchemy (connection pool) is the Python interface to TimescaleDB. Alembic handles all schema migrations.

## Networking: host vs container
- On the host: TimescaleDB = localhost:5433, MongoDB = localhost:27018, Redis = host port from docker-compose.yml.
- Inside Docker (Airflow containers): use SERVICE NAMES and INTERNAL ports (Timescale 5432, Mongo 27017, Redis 6379; confirm service names in docker-compose.yml). Never 5433/27018.
- Same code, different env vars only — no code changes between host and container.

## Schema / Data contracts
- **ohlcv**: (symbol TEXT, timestamp TIMESTAMPTZ, open, high, low, close, volume, vwap NUMERIC) — PK (symbol, timestamp), hypertable on timestamp. Daily bars; validators compare the bar's date (IST) with `ds`.
- **fundamentals**: (symbol TEXT PK, pe_ratio, pb_ratio, market_cap, roe, debt_equity NUMERIC, updated_at TIMESTAMPTZ).
- **technical_indicators**: (symbol TEXT, timestamp TIMESTAMPTZ, sma_20, sma_50, sma_200, rsi_14, macd, macd_signal, macd_hist, bb_upper, bb_middle, bb_lower NUMERIC) — PK (symbol, timestamp). In 1.4, sma_200 is left NULL (needs 200 days of history; out of scope).
- **MongoDB news_articles**: unique index on `url`; fields: ticker[], headline, summary, published_ist, source, url, sentiment (null until Step 2.1). News validators use THESE names.
- **Redis keys**: `price:{SYMBOL}` TTL=60s, `index:NIFTY50` TTL=30s (live DAG only). The daily end-of-day DAG uses `settings.REDIS_EOD_TTL` (default 18h) because 60s would expire right after market close.

## Existing code to reuse (do not duplicate)
- `src/database/postgres.py` (engine, connection_scope, check_connection)
- `src/storage/timescale.py` (TimescaleStore), `src/database/data_store.py` (DataStore facade over TimescaleStore, MongoStore, RedisCache)
- `src/data_ingestion/`: stock_fetcher, news_scraper, ticker_matcher, load_to_db, fetch_fundamentals
- `src/pipeline/pipeline_runner.py` (earlier 5-stage orchestrator, `python main.py run-pipeline`) and `src/pipeline/scheduler.py` (APScheduler). Reuse their stage logic inside the new `extract.py` / `load.py` where it fits. Once the Airflow DAG passes the 1.4-S8 drills, Airflow supersedes the APScheduler scheduler. Do NOT delete scheduler.py or pipeline_runner.py unless I say so.

## Pipeline design rules (Step 1.4)
- Every pipeline function takes `ds: str` ("YYYY-MM-DD"). Never `datetime.now()` / `today()`. In the DAG, `ds` comes only from the Airflow context.
- Idempotent: rerunning the same `ds` gives the same result with no duplicates (UPSERT on primary keys, unique `url` in Mongo, staging files overwritten).
- Tasks hand off FILE PATHS (`data/staging/{ds}/ohlcv.parquet`, `fundamentals.parquet`, `news.json`, `indicators.parquet`), never DataFrames (Airflow XCom lives in the metadata DB).
- Validators return `ValidationResult` objects and never raise; `raise_if_failed()` raises `DataQualityError`. Validate BEFORE storing. No great_expectations.
- `notify()` (Telegram/email/console) must NEVER raise — a broken alert must not crash the pipeline.
- Indicators: no look-ahead bias; ~60 trading days of history needed for MA50/MACD; history loaded from DataStore for dates before `ds` only.
- NSE holiday list lives in `config/nse_holidays.py` and is filled by me from NSE's official calendar. Never invent holiday dates.

## Settings added in Step 1.4
`.env`-driven: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, SMTP_HOST/PORT/USER/PASSWORD/ALERT_TO, ALERT_CHANNELS (telegram,email,console), MIN_SYMBOL_COVERAGE (default 0.9), REDIS_EOD_TTL (default 18h), AIRFLOW_UID, Airflow admin credentials. `.env` is git-ignored; `.env.example` has placeholders only.

## DAGs (target design)
- `nse_daily_pipeline`: schedule `15 16 * * 1-5`, Asia/Kolkata, catchup=False, max_active_runs=1, retries=2. Order: check_trading_day -> fetch_ohlcv / fetch_fundamentals (Fridays only) / fetch_news -> compute_indicators -> store (trigger_rule none_failed) -> update_redis. Alerts via on_failure_callback (not a trailing one_failed task).
- `nse_live_quotes` (stretch): `*/5 9-15 * * 1-5` + window check 09:15–15:30 IST; Redis only; TTL 60s / 30s.

## Progress checklist — Step 1.3
- [x] S0 — docker-compose.yml + .env.example + settings.py + requirements.txt updated; CONTEXT.md created
- [x] S1 — src/database/postgres.py (SQLAlchemy engine + QueuePool + connection_scope + check_connection)
- [x] S2 — Migration: CREATE TABLE ohlcv + SELECT create_hypertable(...)
- [x] S3 — Migration: CREATE TABLE fundamentals
- [x] S4 — Migration: CREATE TABLE technical_indicators
- [x] S5 — `src/storage/timescale.py`: TimescaleStore — insert_ohlcv(), get_ohlcv()
- [x] S6 — `src/database/data_store.py`: DataStore facade over TimescaleDB, MongoStore, and RedisCache
- [x] S7 — `tests/test_database_stores.py`: unit tests (mongomock + fakeredis) + integration tests (@pytest.mark.integration, auto-skipped); pytest.ini registers the marker
- [x] S8 — `src/data_ingestion/load_to_db.py`: load_ohlcv_from_csv_dir(), load_news_from_snapshot(), init_mongo_indexes(); `python main.py load-db` / `init-db`; after first load call CALL refresh_continuous_aggregate('ohlcv_weekly', NULL, NULL) in autocommit
- [x] S9 — `src/data_ingestion/fetch_fundamentals.py` (yfinance .info; tolerates missing keys; 1.2 s sleep between calls; `python main.py load-fundamentals`) and `sql/mastery_query.sql` (CTE + window-function screener: latest close within 5 % of 52-week low AND pe_ratio < 15)
- [ ] S10 — Benchmark get_ohlcv() (DB) vs CSV read; document results in CONTEXT.md

## Built earlier for Step 1.4 (APScheduler version — kept, later superseded by Airflow)
- [x] S11 — `src/pipeline/pipeline_runner.py`: 5-stage orchestrator; run_full_pipeline() with stage-level error isolation; `python main.py run-pipeline`
- [x] S12 — `src/pipeline/scheduler.py`: APScheduler BlockingScheduler + CronTrigger (IST); SIGTERM handler; `python main.py start-scheduler [--once]`
- [x] S13 — `tests/test_pipeline_runner.py`: 15 unit tests (stages + orchestration) with mock patches; no network

## Progress checklist — Step 1.4 (Airflow pipeline; session IDs prefixed "1.4-")
- [x] 1.4-S0 — python-dotenv + `.env`-driven settings (DB, secrets, alert channels); `.env.example`; `.env` git-ignored
- [ ] 1.4-S1 — `src/quality/validators.py`: ValidationResult, DataQualityError, OHLCV / fundamentals / news checks; `python -m src.quality.validators`; tests/test_validators.py
- [ ] 1.4-S2 — `src/alerts/notifier.py`: Telegram + email + console, never raises; `python -m src.alerts.notifier`; tests/test_notifier.py
- [ ] 1.4-S3 — `src/analytics/indicators.py`: sma_20/50, rsi_14 (Wilder), macd, bollinger; compute_indicators(ohlcv_df, target_date); tests/test_indicators.py
- [ ] 1.4-S4 — `src/pipeline/extract.py` + `config/nse_holidays.py`: fetch_ohlcv/fundamentals/news tasks -> validate -> stage parquet/json; is_trading_day(); tests/test_extract.py
- [ ] 1.4-S5 — `src/pipeline/load.py`: compute_indicators_task, store_task (idempotent upserts), update_redis_task (EOD TTL); tests/test_load.py
- [ ] 1.4-S6 — docker-compose: airflow-db, airflow-init, api-server, scheduler, dag-processor; docker/airflow/Dockerfile; healthchecks; one-command `docker compose up -d --build`
- [ ] 1.4-S7 — `dags/nse_daily_pipeline.py` (16:15 IST, Mon–Fri) with failure alerts
- [ ] 1.4-S8 — `scripts/stack_health.sh`, `docs/PIPELINE_RUNBOOK.md`, failure drills (clear one task, alert on bad data, rerun same date = no duplicates)
- [ ] 1.4-S9 — (stretch) `dags/nse_live_quotes.py` + `src/pipeline/live.py`; tests/test_live.py