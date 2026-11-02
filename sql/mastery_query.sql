-- sql/mastery_query.sql
--
-- "Near 52-Week Low + Low PE" screener
--
-- Returns NIFTY 50 stocks whose latest closing price is within 5 % of their
-- 52-week low AND whose pe_ratio (trailing PE) is below 15.
--
-- WHY a CTE + WINDOW FUNCTION instead of a Python loop?
-- -------------------------------------------------------
-- A Python loop would issue one SQL round-trip per symbol (~48 for NIFTY 50,
-- thousands for a real universe), paying network-latency * N.  A window
-- function computes MIN/MAX over every symbol in a single sequential scan of
-- the ohlcv hypertable — TimescaleDB chunks mean only the relevant 365-day
-- chunks are read.  The database engine can also pipeline the window agg and
-- the final filter without materialising intermediate rows, so the plan is
-- dramatically cheaper in both I/O and CPU.  CTEs keep each logical step
-- readable and independently testable without sacrificing that single-pass
-- efficiency (PostgreSQL inlines non-recursive CTEs by default since v12).
-- -------------------------------------------------------

-- ── Step 1 ──────────────────────────────────────────────────────────────────
-- Compute per-symbol stats over the last 365 calendar days (≈ 252 trading
-- days).  Using INTERVAL '365 days' is simpler than counting trading days and
-- gives the same result for a daily-bar OHLCV table with no intraday gaps.
WITH price_stats AS (
    SELECT
        symbol,

        -- 52-week low: minimum daily close in the lookback window
        MIN(close) OVER (
            PARTITION BY symbol
            ORDER BY timestamp
            RANGE BETWEEN INTERVAL '365 days' PRECEDING AND CURRENT ROW
        ) AS low_52w,

        -- 52-week high: kept for context / future screeners
        MAX(close) OVER (
            PARTITION BY symbol
            ORDER BY timestamp
            RANGE BETWEEN INTERVAL '365 days' PRECEDING AND CURRENT ROW
        ) AS high_52w,

        -- Row number descending so we can isolate the LATEST bar cheaply
        ROW_NUMBER() OVER (
            PARTITION BY symbol
            ORDER BY timestamp DESC
        ) AS rn,

        close  AS latest_close,
        timestamp
    FROM ohlcv
    -- Pre-filter to the lookback window so TimescaleDB only scans recent chunks
    WHERE timestamp >= NOW() - INTERVAL '365 days'
),

-- ── Step 2 ──────────────────────────────────────────────────────────────────
-- Keep only the most-recent row per symbol (rn = 1 carries the rolling
-- window values computed up to the latest timestamp).
latest AS (
    SELECT
        symbol,
        latest_close,
        low_52w,
        high_52w,
        timestamp AS latest_date,
        -- Distance from 52-week low, expressed as a fraction of that low.
        -- Formula: (close - low_52w) / low_52w
        -- 0.00 = at the low; 0.05 = exactly 5 % above the low.
        ROUND(
            (latest_close - low_52w) / NULLIF(low_52w, 0),
            4
        ) AS pct_above_52w_low
    FROM price_stats
    WHERE rn = 1
)

-- ── Step 3 ──────────────────────────────────────────────────────────────────
-- Join to fundamentals and apply the two screening criteria:
--   • within 5 % of 52-week low  → pct_above_52w_low <= 0.05
--   • trailing PE below 15       → pe_ratio < 15  (NULLs excluded implicitly)
SELECT
    l.symbol,
    l.latest_date,
    ROUND(l.latest_close::NUMERIC, 2)          AS close,
    ROUND(l.low_52w::NUMERIC, 2)               AS low_52w,
    ROUND(l.high_52w::NUMERIC, 2)              AS high_52w,
    ROUND((l.pct_above_52w_low * 100)::NUMERIC, 2) AS pct_above_low,  -- human-readable %
    ROUND(f.pe_ratio::NUMERIC, 2)              AS pe_ratio,
    ROUND(f.pb_ratio::NUMERIC, 2)              AS pb_ratio,
    ROUND((f.market_cap / 1e9)::NUMERIC, 2)   AS market_cap_bn        -- display in billions
FROM latest    l
JOIN fundamentals f USING (symbol)
WHERE
    -- Criterion 1: price is within 5 % of its 52-week low
    l.pct_above_52w_low <= 0.05

    -- Criterion 2: trailing PE is below 15 AND is not NULL
    -- (pe_ratio IS NULL means data unavailable — those rows are excluded)
    AND f.pe_ratio IS NOT NULL
    AND f.pe_ratio < 15
ORDER BY
    l.pct_above_52w_low ASC,   -- closest to 52-week low first
    f.pe_ratio          ASC;   -- then cheapest by PE within that band
