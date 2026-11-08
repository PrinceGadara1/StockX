"""
tests/test_settings_env.py

Step 1.4: Unit tests for environment variable configuration, secrets handling,
and .env loading in config/settings.py.

Tests:
1. defaults load correctly for host deployment (localhost:5433, localhost:27018);
   and verify container configuration via env vars (timescaledb:5432, mongo:27017).
2. real environment variables always override .env file entries (override=False).
3. require_secrets raises ValueError naming all missing or empty variables, and
   passes when all secrets are present.
"""

from __future__ import annotations

import importlib
import os
from unittest.mock import patch

import pytest
from dotenv import load_dotenv

import config.settings as settings
from config.settings import require_secrets


# ---------------------------------------------------------------------------
# Test: Defaults load for host environment
# ---------------------------------------------------------------------------

def test_host_defaults_load(monkeypatch):
    """
    Verify that default connection parameters match host port mappings
    (localhost:5433 for TimescaleDB, localhost:27018 for MongoDB, localhost:6379 for Redis),
    and all expected settings attributes are present.
    """
    # Remove env overrides to test baseline fallback defaults
    env_keys_to_clear = [
        "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD",
        "MONGO_URI", "MONGO_DB",
        "REDIS_HOST", "REDIS_PORT", "REDIS_DB", "REDIS_PASSWORD",
        "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID",
        "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "SMTP_ALERT_TO",
        "ALERT_CHANNELS",
    ]
    for key in env_keys_to_clear:
        monkeypatch.delenv(key, raising=False)

    # Patch load_dotenv to a no-op so .env file does not pollute clean default test
    with patch("dotenv.load_dotenv", return_value=True):
        reloaded = importlib.reload(settings)

    # TimescaleDB / PostgreSQL defaults (host port 5433 per docker-compose mapping)
    assert reloaded.POSTGRES_HOST == "localhost"
    assert reloaded.POSTGRES_PORT == 5433
    assert reloaded.POSTGRES_DB == "stockx"
    assert reloaded.POSTGRES_USER == "stockx_user"
    assert reloaded.POSTGRES_PASSWORD == "changeme"
    assert reloaded.get_sqlalchemy_url() == "postgresql+psycopg2://stockx_user:changeme@localhost:5433/stockx"

    # MongoDB defaults (host port 27018 per docker-compose mapping)
    assert reloaded.MONGO_URI == "mongodb://stockx_user:changeme@localhost:27018"
    assert reloaded.MONGO_DB == "stockx"

    # Redis defaults
    assert reloaded.REDIS_HOST == "localhost"
    assert reloaded.REDIS_PORT == 6379
    assert reloaded.REDIS_DB == 0
    assert reloaded.REDIS_PASSWORD == "changeme"

    # Secrets defaults (empty strings, not crashed)
    assert reloaded.TELEGRAM_BOT_TOKEN == ""
    assert reloaded.TELEGRAM_CHAT_ID == ""
    assert reloaded.SMTP_USER == ""
    assert reloaded.SMTP_PASSWORD == ""
    assert reloaded.SMTP_ALERT_TO == ""

    # Alert channels default list
    assert isinstance(reloaded.ALERT_CHANNELS, list)
    assert "telegram" in reloaded.ALERT_CHANNELS
    assert "email" in reloaded.ALERT_CHANNELS
    assert "console" in reloaded.ALERT_CHANNELS


def test_container_configuration_via_env(monkeypatch):
    """
    Verify that the exact same code runs inside Docker containers purely by
    changing environment variables (service names and internal ports:
    timescaledb:5432, mongo:27017, redis:6379) without code changes.
    """
    monkeypatch.setenv("POSTGRES_HOST", "timescaledb")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "stockx_prod")
    monkeypatch.setenv("POSTGRES_USER", "prod_user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "secret123")
    monkeypatch.setenv("MONGO_URI", "mongodb://prod_user:secret123@mongo:27017")
    monkeypatch.setenv("REDIS_HOST", "redis")
    monkeypatch.setenv("REDIS_PORT", "6379")

    reloaded = importlib.reload(settings)

    assert reloaded.POSTGRES_HOST == "timescaledb"
    assert reloaded.POSTGRES_PORT == 5432
    assert reloaded.get_sqlalchemy_url() == "postgresql+psycopg2://prod_user:secret123@timescaledb:5432/stockx_prod"
    assert reloaded.MONGO_URI == "mongodb://prod_user:secret123@mongo:27017"
    assert reloaded.REDIS_HOST == "redis"


# ---------------------------------------------------------------------------
# Test: Real environment variable overrides .env
# ---------------------------------------------------------------------------

def test_real_env_var_overrides_dotenv(tmp_path, monkeypatch):
    """
    Verify that real environment variables in os.environ always override values
    defined in a .env file (load_dotenv with override=False).
    """
    fake_dotenv = tmp_path / ".env"
    fake_dotenv.write_text(
        "POSTGRES_PORT=5433\n"
        "TELEGRAM_CHAT_ID=from_dotenv_file\n"
        "ALERT_CHANNELS=console\n"
    )

    # Set real environment variables prior to loading .env
    monkeypatch.setenv("POSTGRES_PORT", "9999")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "from_real_environment")

    # Load the fake .env with override=False
    load_dotenv(dotenv_path=fake_dotenv, override=False)

    # Real env vars must be preserved
    assert os.environ["POSTGRES_PORT"] == "9999"
    assert os.environ["TELEGRAM_CHAT_ID"] == "from_real_environment"
    # Unset env vars in real env should take the .env value
    assert os.environ["ALERT_CHANNELS"] == "console"

    # Reload settings module to test module-level binding
    reloaded = importlib.reload(settings)
    assert reloaded.POSTGRES_PORT == 9999
    assert reloaded.TELEGRAM_CHAT_ID == "from_real_environment"
    assert reloaded.ALERT_CHANNELS == ["console"]


# ---------------------------------------------------------------------------
# Test: require_secrets helper
# ---------------------------------------------------------------------------

def test_require_secrets_raises_on_missing_keys(monkeypatch):
    """
    require_secrets must raise ValueError naming all missing variables.
    """
    monkeypatch.delenv("NONEXISTENT_SECRET_A", raising=False)
    monkeypatch.delenv("NONEXISTENT_SECRET_B", raising=False)

    with pytest.raises(ValueError) as exc_info:
        require_secrets(["NONEXISTENT_SECRET_A", "NONEXISTENT_SECRET_B"])

    err_msg = str(exc_info.value)
    assert "NONEXISTENT_SECRET_A" in err_msg
    assert "NONEXISTENT_SECRET_B" in err_msg
    assert "Missing required secrets" in err_msg


def test_require_secrets_raises_on_empty_or_whitespace_values(monkeypatch):
    """
    Empty strings or whitespace-only values must be treated as missing.
    """
    monkeypatch.setenv("EMPTY_SECRET", "")
    monkeypatch.setenv("WHITESPACE_SECRET", "   ")

    with pytest.raises(ValueError) as exc_info:
        require_secrets(["EMPTY_SECRET", "WHITESPACE_SECRET"])

    err_msg = str(exc_info.value)
    assert "EMPTY_SECRET" in err_msg
    assert "WHITESPACE_SECRET" in err_msg


def test_require_secrets_passes_when_all_present(monkeypatch):
    """
    When all requested secrets are present and non-empty, require_secrets returns None.
    """
    monkeypatch.setenv("SECRET_ALPHA", "token123")
    monkeypatch.setenv("SECRET_BETA", "chat456")

    # Should not raise for list or single string
    require_secrets(["SECRET_ALPHA", "SECRET_BETA"])
    require_secrets("SECRET_ALPHA")

