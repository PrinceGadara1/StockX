"""
src/alerts/notifier.py

Multi-channel notification dispatcher (Telegram, Email, Console) for pipeline alerts.

Design principle:
notify() must NEVER raise an exception under any circumstance.
A broken alert channel (e.g. invalid Telegram token, unreachable SMTP host,
network timeout) must never crash the pipeline that it is monitoring.
"""

from email.message import EmailMessage
import smtplib
from typing import Any
import requests

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _send_console(subject: str, body: str, level: str = "error") -> None:
    """Log the alert to console and file via standard logger."""
    msg = f"ALERT [{level.upper()}] {subject}\n{body}"
    lvl = level.lower().strip()
    if lvl == "error":
        logger.error(msg)
    elif lvl in ("warning", "warn"):
        logger.warning(msg)
    else:
        logger.info(msg)


def _send_telegram(subject: str, body: str, level: str = "error") -> None:
    """
    Send an alert via Telegram Bot API sendMessage.
    Truncates body to 4096 characters per Telegram limits with a 10s timeout.
    """
    token = getattr(settings, "TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = getattr(settings, "TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise ValueError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")

    # Telegram limit is 4096 characters per message.
    # Truncate body if necessary to ensure the entire message fits.
    max_len = 4096
    prefix = f"[{level.upper()}] {subject}\n\n" if subject else ""
    max_body_len = max_len - len(prefix)

    if len(body) > max_body_len:
        body = body[: max(0, max_body_len - 3)] + "..."

    text = f"{prefix}{body}"
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
    }
    response = requests.post(url, json=payload, timeout=10)
    response.raise_for_status()


def _send_email(subject: str, body: str, level: str = "error") -> None:
    """
    Send an alert via SMTP with STARTTLS (compatible with Gmail App Passwords).
    """
    host = getattr(settings, "SMTP_HOST", "").strip()
    port = int(getattr(settings, "SMTP_PORT", 587))
    user = getattr(settings, "SMTP_USER", "").strip()
    password = getattr(settings, "SMTP_PASSWORD", "").strip()
    alert_to = getattr(settings, "SMTP_ALERT_TO", "").strip()

    if not (host and user and password and alert_to):
        raise ValueError("Incomplete SMTP settings (host, user, password, or alert_to missing)")

    msg = EmailMessage()
    msg["Subject"] = f"[{level.upper()}] {subject}"
    msg["From"] = user
    msg["To"] = alert_to
    msg.set_content(body)

    with smtplib.SMTP(host, port, timeout=10) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)


def format_validation_failures(results: list[Any], ds: str) -> str:
    """
    Format a readable message listing only failed ValidationResult items.

    Args:
        results: list of ValidationResult objects.
        ds: date partition string (YYYY-MM-DD).

    Returns:
        Readable multi-line string summarizing failures.
    """
    failures = [r for r in results if not getattr(r, "passed", True)]
    if not failures:
        return f"All data quality checks passed for date {ds}."

    lines = [
        f"Data Quality Validation Failure for {ds} ({len(failures)} failed check(s)):",
        "=" * 60,
    ]
    for r in failures:
        name = getattr(r, "name", "unknown_check")
        severity = getattr(r, "severity", "ERROR")
        details = getattr(r, "details", "")
        if details:
            lines.append(f" - [{severity}] {name}: {details}")
        else:
            lines.append(f" - [{severity}] {name}")

    return "\n".join(lines)


def notify(subject: str, body: str, level: str = "error") -> None:
    """
    Send alert notification to configured channels in settings.ALERT_CHANNELS
    (e.g. telegram, email, console).

    CRITICAL INVARIANT:
    notify() must NEVER raise an exception under any circumstance.
    A failure in the alerting infrastructure (e.g. invalid Telegram token,
    unreachable SMTP server, network timeout, rate limit) must never crash
    the pipeline it is guarding. All errors are caught and logged, falling
    back to console if a channel fails or lacks credentials.
    """
    try:
        raw_channels = getattr(settings, "ALERT_CHANNELS", ["console"])
        if isinstance(raw_channels, str):
            channels = [c.strip().lower() for c in raw_channels.split(",") if c.strip()]
        else:
            channels = [str(c).strip().lower() for c in raw_channels if str(c).strip()]

        if not channels:
            channels = ["console"]

        console_logged = False

        for channel in channels:
            if channel == "telegram":
                token = getattr(settings, "TELEGRAM_BOT_TOKEN", "").strip()
                chat_id = getattr(settings, "TELEGRAM_CHAT_ID", "").strip()

                if not token or not chat_id:
                    # Missing credentials: skip channel and fallback to console
                    logger.warning(
                        "Telegram alert skipped: missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID. Falling back to console."
                    )
                    if not console_logged:
                        _send_console(subject, body, level)
                        console_logged = True
                    continue

                try:
                    _send_telegram(subject, body, level)
                    logger.info("Telegram alert sent successfully.")
                except Exception as exc:
                    # Broken alert must not crash the pipeline: catch, log, and fallback
                    logger.error("Failed to send Telegram alert: %s. Falling back to console.", exc)
                    if not console_logged:
                        _send_console(subject, body, level)
                        console_logged = True

            elif channel == "email":
                host = getattr(settings, "SMTP_HOST", "").strip()
                user = getattr(settings, "SMTP_USER", "").strip()
                password = getattr(settings, "SMTP_PASSWORD", "").strip()
                alert_to = getattr(settings, "SMTP_ALERT_TO", "").strip()

                if not (host and user and password and alert_to):
                    # Missing credentials: skip channel and fallback to console
                    logger.warning(
                        "Email alert skipped: missing SMTP credentials (host/user/password/alert_to). Falling back to console."
                    )
                    if not console_logged:
                        _send_console(subject, body, level)
                        console_logged = True
                    continue

                try:
                    _send_email(subject, body, level)
                    logger.info("Email alert sent successfully to %s.", alert_to)
                except Exception as exc:
                    # Broken alert must not crash the pipeline: catch, log, and fallback
                    logger.error("Failed to send Email alert: %s. Falling back to console.", exc)
                    if not console_logged:
                        _send_console(subject, body, level)
                        console_logged = True

            elif channel == "console":
                if not console_logged:
                    _send_console(subject, body, level)
                    console_logged = True

            else:
                logger.warning("Unrecognized alert channel '%s'. Falling back to console.", channel)
                if not console_logged:
                    _send_console(subject, body, level)
                    console_logged = True

    except Exception as exc:
        # Ultimate fail-safe: notify() must NEVER raise
        logger.critical("Unexpected error inside notify(): %s", exc)


if __name__ == "__main__":
    from src.quality.validators import ValidationResult

    print("=" * 65)
    print("StockX Alert Notifier Demo")
    print("=" * 65)

    sample_results = [
        ValidationResult(name="ohlcv_row_count_positive", passed=True, details="Found 50 rows"),
        ValidationResult(
            name="ohlcv_no_nan_close",
            passed=False,
            severity="ERROR",
            details="Found 1 NaN value(s) in 'close' column",
        ),
        ValidationResult(
            name="ohlcv_high_gte_low",
            passed=False,
            severity="ERROR",
            details="Found 1 row(s) where high < low",
        ),
    ]

    formatted_msg = format_validation_failures(sample_results, ds="2026-11-06")
    print("\n[Demo] Formatted failure message:")
    print(formatted_msg)

    print("\n[Demo] Dispatching alert via notify()...")
    notify(
        subject="Pipeline Validation Alert [2026-11-06]",
        body=formatted_msg,
        level="error",
    )
    print("\n[Demo] notify() finished cleanly without raising.")

