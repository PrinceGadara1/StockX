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
- [ ] S1 — Alembic initialised (`alembic init alembic`); `alembic/env.py` wired to SQLAlchemy URL from settings
- [ ] S2 — Migration: CREATE TABLE ohlcv + SELECT create_hypertable(...)
- [ ] S3 — Migration: CREATE TABLE fundamentals
- [ ] S4 — Migration: CREATE TABLE technical_indicators
- [ ] S5 — `src/storage/timescale.py`: TimescaleStore — insert_ohlcv(), get_ohlcv()
- [ ] S6 — `src/storage/mongo_store.py`: MongoStore — insert_news(), get_news_by_ticker()
- [ ] S7 — `src/storage/redis_store.py`: RedisStore — set_price(), get_price(), set_index(), get_index()
- [ ] S8 — `src/storage/datastore.py`: DataStore facade — wraps all three stores, single import
- [ ] S9 — Tests: test_timescale.py, test_mongo_store.py, test_redis_store.py (offline, use mongomock/fakeredis)
- [ ] S10 — Benchmark get_ohlcv() (DB) vs CSV read; document results in CONTEXT.md
