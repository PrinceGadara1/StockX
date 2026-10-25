"""
src/utils/logger.py

Shared logging configuration. Every module gets its logger from here instead
of calling print(). This is called out explicitly in the roadmap's "Common
Mistakes" box — print() statements vanish once you run things unattended
(cron, Airflow, etc.), but log files persist and are searchable/filterable.
"""

import logging
import sys
from datetime import datetime

from config.settings import LOG_DIR, LOG_LEVEL


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger that writes to both a daily log file and
    stdout. Safe to call repeatedly (e.g. once per module) — it won't
    duplicate handlers on a logger that's already configured.

    Args:
        name: usually __name__ of the calling module, so log lines show
              exactly which file/function emitted them.

    Returns:
        A logging.Logger instance ready to use.
    """
    logger = logging.getLogger(name)

    # Guard against adding duplicate handlers if get_logger() is called
    # more than once for the same logger name (e.g. across module reloads).
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — one file per calendar day, so a multi-day run history
    # doesn't all pile into a single ever-growing file.
    log_filename = LOG_DIR / f"pipeline_{datetime.now():%Y%m%d}.log"
    file_handler = logging.FileHandler(log_filename, encoding="utf-8")
    file_handler.setFormatter(formatter)

    # Console handler — so you still see progress live while developing.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
