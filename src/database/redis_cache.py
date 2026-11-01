"""
src/database/redis_cache.py

Redis client and caching operations for stock prices and market index values.
Tolerates Redis downtime gracefully (cache misses / no-ops) so application
continues functioning even if Redis is unavailable.
"""

from __future__ import annotations

from typing import Any

import redis

from config.settings import (
    INDEX_TTL_SECONDS,
    PRICE_TTL_SECONDS,
    REDIS_DB,
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

_client: redis.Redis | None = None
INDEX_KEY = "index:NIFTY50"


def get_client() -> redis.Redis:
    """
    Return the lazily created singleton Redis client with decode_responses=True.
    Configured with reasonable socket timeouts so operations fail fast if Redis is down.
    """
    global _client
    if _client is None:
        _client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            password=REDIS_PASSWORD or None,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        logger.info(
            "Initialized Redis client singleton (%s:%d db=%d)",
            REDIS_HOST,
            REDIS_PORT,
            REDIS_DB,
        )
    return _client


def ping() -> bool:
    """
    Health check for Redis.
    Returns True if alive and responding, False otherwise.
    """
    try:
        client = get_client()
        return bool(client.ping())
    except redis.RedisError as exc:
        logger.warning("Redis health check failed: %s", exc)
        return False
    except Exception as exc:
        logger.warning("Unexpected error during Redis ping: %s", exc)
        return False


def set_price(symbol: str, price: float | int | str, ttl: int | None = None) -> bool | None:
    """
    Cache latest price for a stock symbol with TTL.
    Key format: price:{SYMBOL}

    Args:
        symbol: Stock symbol (e.g., 'RELIANCE' or 'TCS.NS').
        price: Price value to store.
        ttl: Time-to-live in seconds (defaults to PRICE_TTL_SECONDS).

    Returns:
        True on success, None if Redis is unreachable / error.
    """
    if ttl is None:
        ttl = PRICE_TTL_SECONDS

    clean_symbol = symbol.strip().upper()
    key = f"price:{clean_symbol}"

    try:
        client = get_client()
        client.set(key, str(price), ex=ttl)
        return True
    except redis.RedisError as exc:
        logger.warning("Failed to set Redis price for %s: %s", key, exc)
        return None
    except Exception as exc:
        logger.warning("Unexpected error setting price for %s: %s", key, exc)
        return None


def get_price(symbol: str) -> float | None:
    """
    Retrieve cached price for a stock symbol.

    Args:
        symbol: Stock symbol (e.g., 'RELIANCE').

    Returns:
        float price if cached, None if expired, missing, or Redis is down.
    """
    clean_symbol = symbol.strip().upper()
    key = f"price:{clean_symbol}"

    try:
        client = get_client()
        val = client.get(key)
        if val is None:
            return None
        return float(val)
    except (ValueError, TypeError) as exc:
        logger.warning("Invalid price value in Redis for key %s: %s", key, exc)
        return None
    except redis.RedisError as exc:
        logger.warning("Failed to get price from Redis for %s: %s", key, exc)
        return None
    except Exception as exc:
        logger.warning("Unexpected error getting price for %s: %s", key, exc)
        return None


def set_index_value(value: float | int | str, ttl: int | None = None) -> bool | None:
    """
    Cache index value for NIFTY50 with TTL.
    Key format: index:NIFTY50

    Args:
        value: NIFTY 50 index level.
        ttl: Time-to-live in seconds (defaults to INDEX_TTL_SECONDS).

    Returns:
        True on success, None if Redis is unreachable / error.
    """
    if ttl is None:
        ttl = INDEX_TTL_SECONDS

    try:
        client = get_client()
        client.set(INDEX_KEY, str(value), ex=ttl)
        return True
    except redis.RedisError as exc:
        logger.warning("Failed to set Redis index value (%s): %s", INDEX_KEY, exc)
        return None
    except Exception as exc:
        logger.warning("Unexpected error setting Redis index value: %s", exc)
        return None


def get_index_value() -> float | None:
    """
    Retrieve cached NIFTY 50 index value.

    Returns:
        float index value if cached, None if expired, missing, or Redis is down.
    """
    try:
        client = get_client()
        val = client.get(INDEX_KEY)
        if val is None:
            return None
        return float(val)
    except (ValueError, TypeError) as exc:
        logger.warning("Invalid index value in Redis for key %s: %s", INDEX_KEY, exc)
        return None
    except redis.RedisError as exc:
        logger.warning("Failed to get index value from Redis: %s", exc)
        return None
    except Exception as exc:
        logger.warning("Unexpected error getting index value from Redis: %s", exc)
        return None


def get_many_prices(symbols: list[str]) -> dict[str, float | None]:
    """
    Retrieve multiple stock prices in a single round trip using MGET.

    Args:
        symbols: List of stock symbols to fetch.

    Returns:
        Dictionary mapping each requested symbol to float price (or None if missing/down).
    """
    if not symbols:
        return {}

    keys = [f"price:{s.strip().upper()}" for s in symbols]

    try:
        client = get_client()
        raw_values = client.mget(keys)
        results: dict[str, float | None] = {}
        for sym, val in zip(symbols, raw_values):
            if val is not None:
                try:
                    results[sym] = float(val)
                except (ValueError, TypeError):
                    results[sym] = None
            else:
                results[sym] = None
        return results
    except redis.RedisError as exc:
        logger.warning("Failed to MGET prices from Redis: %s", exc)
        return {s: None for s in symbols}
    except Exception as exc:
        logger.warning("Unexpected error during MGET prices: %s", exc)
        return {s: None for s in symbols}


def check_connection() -> dict[str, Any]:
    """Check Redis connectivity and return status summary."""
    is_alive = ping()
    info: dict[str, Any] = {}
    if is_alive:
        try:
            info = get_client().info(section="server")
        except Exception:
            pass
    return {
        "status": "connected" if is_alive else "disconnected",
        "redis_version": info.get("redis_version"),
        "host": REDIS_HOST,
        "port": REDIS_PORT,
        "db": REDIS_DB,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(check_connection(), indent=2))
