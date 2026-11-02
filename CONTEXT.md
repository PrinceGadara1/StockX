# StockX — Project Context (read this first)

## Project
NSE/BSE AI Stock Analysis Platform. Step 1.3 = multi-database storage layer.

## Rules for any AI working here
- Read this file first. Open ONLY files named in the task.
- `config/settings.py` is the single source of truth — all constants, URLs, credentials live there.
- Use `src/utils/logger.py` for all logging; never use `print()`.
- Follow the style already in each file (same comment headers, same import order).
- Keep explanations to a short "What to understand" note (max 8 lines).
- Never create extra docs or plan files.

## Stack
| Store | Image | Purpose |
|---|---|---|
| PostgreSQL + TimescaleDB | timescale/timescaledb:latest-pg16 | OHLCV hypertable, fundamentals, technical_indicators |
| MongoDB | mongo:7 | news_articles (unstructured) |
| Redis | redis:7-alpine | Cache only — never primary storage |

SQLAlchemy (connection pool) is the Python interface to TimescaleDB. Alembic handles all schema migrations.

## Schema decisions
- **ohlcv**: (symbol TEXT, timestamp TIMESTAMPTZ, open, high, low, close, volume, vwap NUMERIC) — PK (symbol, timestamp), hypertable on timestamp.
- **fundamentals**: (symbol TEXT PK, pe_ratio, pb_ratio, market_cap, roe, debt_equity NUMERIC, updated_at TIMESTAMPTZ).
- **technical_indicators**: (symbol TEXT, timestamp TIMESTAMPTZ, sma_20, sma_50, sma_200, rsi_14, macd, macd_signal, macd_hist, bb_upper, bb_middle, bb_lower NUMERIC) — PK (symbol, timestamp).
- **MongoDB news_articles**: unique index on `url`; fields: ticker[], headline, summary, published_ist, source, url, sentiment (null until Step 2.1).
- **Redis keys**: `price:{SYMBOL}` TTL=60s, `index:NIFTY50` TTL=30s.

## Progress checklist
- [x] S0 — docker-compose.yml + .env.example + settings.py + requirements.txt updated; CONTEXT.md created
- [x] S1 — src/database/postgres.py (SQLAlchemy engine + QueuePool + connection_scope + check_connection)
- [x] S2 — Migration: CREATE TABLE ohlcv + SELECT create_hypertable(...)
- [x] S3 — Migration: CREATE TABLE fundamentals
- [x] S4 — Migration: CREATE TABLE technical_indicators
- [x] S5 — `src/storage/timescale.py`: TimescaleStore — insert_ohlcv(), get_ohlcv()
- [x] S6 — `src/database/data_store.py`: DataStore facade over TimescaleDB, MongoStore, and RedisCache
- [x] S7 — `tests/test_database_stores.py`: unit tests (mongomock + fakeredis) + integration tests (@pytest.mark.integration, auto-skipped); pytest.ini registers the marker
- [x] S8 — `src/data_ingestion/load_to_db.py`: load_ohlcv_from_csv_dir(), load_news_from_snapshot(), init_mongo_indexes(); `python main.py load-db` / `init-db`; after first load call CALL refresh_continuous_aggregate('ohlcv_weekly', NULL, NULL) in autocommit
- [x] S9 — `src/data_ingestion/fetch_fundamentals.py`: yfinance .info fetch for trailingPE/priceToBook/marketCap/returnOnEquity/debtToEquity; tolerates missing keys (NULL); 1.2 s sleep between calls; `python main.py load-fundamentals`. `sql/mastery_query.sql`: CTE + window-function screener — latest close within 5 % of 52-week low AND pe_ratio < 15, pe_ratio NULL rows excluded.
- [ ] S10 — Benchmark get_ohlcv() (DB) vs CSV read; document results in CONTEXT.md

## What to understand — CTE + window function vs Python loop
- A Python loop issues one SQL round-trip per symbol; for 48 symbols that is 48× network latency.
- A window function (MIN/MAX OVER PARTITION BY symbol ... RANGE ...) computes the 52-week stats
  for every symbol in a single sequential scan — TimescaleDB only reads the relevant recent chunks.
- The database engine can pipeline the window aggregate and the final WHERE filter without
  materialising all intermediate rows, making the plan cheaper in both I/O and CPU.
- PostgreSQL inlines non-recursive CTEs by default (since v12), so each CTE step is readable
  and independently testable with no performance penalty vs writing it as one long query.
- ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY timestamp DESC) isolates the latest bar per
  symbol without a correlated sub-query or a separate GROUP BY pass.
- NULL pe_ratio rows are excluded implicitly by the `AND f.pe_ratio IS NOT NULL` predicate
  rather than in application code, keeping filtering logic co-located with the query.
- Rule of thumb: push aggregation and filtering into the DB; pull only the final result set.
