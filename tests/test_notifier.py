"""
tests/test_notifier.py

Unit tests for alerting notifier across Telegram, Email, and Console.
All network calls are mocked; no real requests or SMTP connections are made.
"""

from email.message import EmailMessage
from unittest.mock import MagicMock, patch
import pytest
import requests

from config import settings
from src.alerts.notifier import (
    format_validation_failures,
    notify,
)
from src.quality.validators import ValidationResult


# ---------------------------------------------------------------------------
# Telegram Tests
# ---------------------------------------------------------------------------

def test_telegram_success(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["telegram"])
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")
    monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", "987654321")

    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        notify("Test Pipeline Alert", "Everything is working fine", level="info")

        mock_post.assert_called_once()
        call_args, call_kwargs = mock_post.call_args
        assert call_args[0] == "https://api.telegram.org/bot123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11/sendMessage"
        assert call_kwargs["timeout"] == 10
        payload = call_kwargs["json"]
        assert payload["chat_id"] == "987654321"
        assert "[INFO] Test Pipeline Alert" in payload["text"]
        assert "Everything is working fine" in payload["text"]


def test_telegram_http_error_swallowed_and_logged(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["telegram"])
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "invalid_token")
    monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", "987654321")

    with patch("requests.post") as mock_post, patch("src.alerts.notifier._send_console") as mock_console:
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.raise_for_status.side_effect = requests.HTTPError("401 Unauthorized")
        mock_post.return_value = mock_response

        # Critical requirement: notify() must NEVER raise
        notify("Test Error", "Some failure occurred", level="error")

        mock_post.assert_called_once()
        mock_console.assert_called_once_with("Test Error", "Some failure occurred", "error")


def test_telegram_network_timeout_swallowed(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["telegram"])
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "valid_token")
    monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", "987654321")

    with patch("requests.post", side_effect=requests.Timeout("Connection timed out")), \
         patch("src.alerts.notifier._send_console") as mock_console:
        # Does not raise
        notify("Timeout Test", "Network died")
        mock_console.assert_called_once()


def test_telegram_truncation_to_4096(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["telegram"])
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "valid_token")
    monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", "987654321")

    huge_body = "x" * 6000

    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        notify("Huge Alert", huge_body, level="error")

        mock_post.assert_called_once()
        payload = mock_post.call_args[1]["json"]
        assert len(payload["text"]) <= 4096
        assert payload["text"].endswith("...")


def test_telegram_missing_credentials_falls_back_to_console(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["telegram"])
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(settings, "TELEGRAM_CHAT_ID", "")

    with patch("requests.post") as mock_post, patch("src.alerts.notifier._send_console") as mock_console:
        notify("Missing Creds", "Body message", level="warning")

        mock_post.assert_not_called()
        mock_console.assert_called_once_with("Missing Creds", "Body message", "warning")


# ---------------------------------------------------------------------------
# Email Tests
# ---------------------------------------------------------------------------

def test_email_success(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["email"])
    monkeypatch.setattr(settings, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(settings, "SMTP_PORT", 587)
    monkeypatch.setattr(settings, "SMTP_USER", "analyst@stockx.local")
    monkeypatch.setattr(settings, "SMTP_PASSWORD", "secret_app_password")
    monkeypatch.setattr(settings, "SMTP_ALERT_TO", "oncall@stockx.local")

    with patch("smtplib.SMTP") as mock_smtp_cls:
        mock_server = MagicMock()
        mock_smtp_cls.return_value.__enter__.return_value = mock_server

        notify("Daily EOD Report", "Report generated successfully", level="info")

        mock_smtp_cls.assert_called_once_with("smtp.gmail.com", 587, timeout=10)
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with("analyst@stockx.local", "secret_app_password")
        mock_server.send_message.assert_called_once()

        sent_msg = mock_server.send_message.call_args[0][0]
        assert isinstance(sent_msg, EmailMessage)
        assert sent_msg["Subject"] == "[INFO] Daily EOD Report"
        assert sent_msg["To"] == "oncall@stockx.local"
        assert sent_msg["From"] == "analyst@stockx.local"
        assert "Report generated successfully" in sent_msg.get_content()


def test_email_smtp_error_swallowed_and_logged(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["email"])
    monkeypatch.setattr(settings, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(settings, "SMTP_USER", "user@example.com")
    monkeypatch.setattr(settings, "SMTP_PASSWORD", "bad_pwd")
    monkeypatch.setattr(settings, "SMTP_ALERT_TO", "to@example.com")

    with patch("smtplib.SMTP") as mock_smtp_cls, patch("src.alerts.notifier._send_console") as mock_console:
        mock_server = MagicMock()
        mock_server.login.side_effect = Exception("SMTPAuthenticationError: 535")
        mock_smtp_cls.return_value.__enter__.return_value = mock_server

        # Must never raise
        notify("Email Fail Alert", "Error details", level="error")

        mock_console.assert_called_once_with("Email Fail Alert", "Error details", "error")


def test_email_missing_credentials_falls_back_to_console(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["email"])
    monkeypatch.setattr(settings, "SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setattr(settings, "SMTP_USER", "")
    monkeypatch.setattr(settings, "SMTP_PASSWORD", "")
    monkeypatch.setattr(settings, "SMTP_ALERT_TO", "")

    with patch("smtplib.SMTP") as mock_smtp_cls, patch("src.alerts.notifier._send_console") as mock_console:
        notify("No Email Creds", "Body message", level="warning")

        mock_smtp_cls.assert_not_called()
        mock_console.assert_called_once_with("No Email Creds", "Body message", "warning")


# ---------------------------------------------------------------------------
# Console and General Error Handling Tests
# ---------------------------------------------------------------------------

def test_console_channel_dispatch(monkeypatch):
    monkeypatch.setattr(settings, "ALERT_CHANNELS", ["console"])

    with patch("src.alerts.notifier.logger") as mock_logger:
        notify("Console Alert", "Direct to console", level="error")
        mock_logger.error.assert_called_once()
        assert "Console Alert" in mock_logger.error.call_args[0][0]


def test_notify_never_raises_on_arbitrary_exception(monkeypatch):
    # Even if settings or internal objects throw unexpected exceptions
    def bomb(*args, **kwargs):
        raise RuntimeError("Catastrophic hardware fault")

    monkeypatch.setattr(settings, "ALERT_CHANNELS", bomb)

    # Calling notify should not raise
    notify("Disaster Test", "Should be swallowed")


# ---------------------------------------------------------------------------
# format_validation_failures Tests
# ---------------------------------------------------------------------------

def test_format_validation_failures_mixed_results():
    results = [
        ValidationResult(name="ohlcv_row_count_positive", passed=True, details="50 rows"),
        ValidationResult(
            name="ohlcv_no_nan_close",
            passed=False,
            severity="ERROR",
            details="Found 2 NaN values",
        ),
        ValidationResult(name="ohlcv_high_gte_low", passed=True, details="OK"),
        ValidationResult(
            name="ohlcv_volume_non_negative",
            passed=False,
            severity="ERROR",
            details="Found 1 negative volume row",
        ),
    ]

    msg = format_validation_failures(results, ds="2026-11-06")

    # Contains date and failure count
    assert "2026-11-06" in msg
    assert "2 failed check(s)" in msg

    # Lists only failed checks
    assert "ohlcv_no_nan_close" in msg
    assert "Found 2 NaN values" in msg
    assert "ohlcv_volume_non_negative" in msg
    assert "Found 1 negative volume row" in msg

    # Passing checks are omitted to keep alerts concise
    assert "ohlcv_row_count_positive" not in msg
    assert "ohlcv_high_gte_low" not in msg


def test_format_validation_failures_all_passed():
    results = [
        ValidationResult(name="ohlcv_row_count_positive", passed=True, details="50 rows"),
        ValidationResult(name="ohlcv_no_nan_close", passed=True, details="No NaNs"),
    ]
    msg = format_validation_failures(results, ds="2026-11-06")
    assert "All data quality checks passed for date 2026-11-06" in msg

