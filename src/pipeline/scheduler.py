"""
src/pipeline/scheduler.py

Step 1.4 — APScheduler wrapper for the automated data pipeline.

Design decisions
----------------
* **APScheduler 3.x BlockingScheduler** — runs in the foreground so a
  `python main.py start-scheduler` process keeps the terminal and shows
  live log output.  A BackgroundScheduler would be appropriate if you
  embed this inside a Flask/FastAPI web server (Phase 2), but for a
  standalone daemon the blocking variant is simpler to reason about.

* **CronTrigger** — uses IST (Asia/Kolkata) timezone so that
  "run at 06:30" always means 06:30 IST regardless of server timezone.
  Scheduled before NSE open (09:15) so fresh OHLCV data is ready.

* **Job store: memory** — suitable for a single-server deployment.
  For multi-server HA you would swap in SQLAlchemyJobStore backed by
  the same TimescaleDB, but that is out of scope for Phase 1.

* **Misfire grace time** — if the server was asleep (weekend, maintenance)
  and the trigger fires late, APScheduler will still run the job as long
  as it's within MISFIRE_GRACE_SECONDS.  After that it's skipped rather
  than cascading stale runs.

* **max_instances=1** — prevents a second pipeline execution from starting
  while the first is still in progress (can happen if a run takes longer
  than the interval between triggers).

Usage:
    python main.py start-scheduler        # run as foreground daemon
    python main.py start-scheduler --once # run once immediately then exit
"""

from __future__ import annotations

import signal
import sys

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from config.settings import (
    SCHEDULER_CRON_EXPRESSION,
    SCHEDULER_TIMEZONE,
    SCHEDULER_MISFIRE_GRACE_SECONDS,
)
from src.pipeline.pipeline_runner import run_full_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# APScheduler clamps max_instances to prevent concurrent duplicate runs.
_MAX_INSTANCES = 1


# ---------------------------------------------------------------------------
# Job wrapper
# ---------------------------------------------------------------------------

def _pipeline_job() -> None:
    """
    Thin wrapper so APScheduler has a named function reference in its logs.

    APScheduler calls this; we delegate immediately to run_full_pipeline()
    so there is no logic here — all orchestration stays in pipeline_runner.py
    and can be tested independently.
    """
    logger.info("APScheduler firing pipeline job...")
    summary = run_full_pipeline()

    # Count how many stages errored so we can emit a single summary log line.
    errors = [k for k, v in summary.items() if isinstance(v, str) and v.startswith("ERROR")]
    if errors:
        logger.error("Pipeline completed with %d stage error(s): %s", len(errors), errors)
    else:
        logger.info("Pipeline completed successfully — all stages passed.")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def start(run_once: bool = False) -> None:
    """
    Start the APScheduler.

    Args:
        run_once: If True, execute the pipeline immediately and exit.
                  Useful for testing the scheduler wiring without waiting
                  for the cron trigger.
    """
    if run_once:
        logger.info("run_once=True — executing pipeline immediately then exiting.")
        _pipeline_job()
        return

    tz = pytz.timezone(SCHEDULER_TIMEZONE)
    trigger = CronTrigger.from_crontab(SCHEDULER_CRON_EXPRESSION, timezone=tz)

    scheduler = BlockingScheduler(timezone=tz)
    scheduler.add_job(
        func=_pipeline_job,
        trigger=trigger,
        id="daily_pipeline",
        name="StockX Daily Data Pipeline",
        max_instances=_MAX_INSTANCES,
        misfire_grace_time=SCHEDULER_MISFIRE_GRACE_SECONDS,
        coalesce=True,   # if multiple misfired triggers queued up, run only once
    )

    # Gracefully shut down on SIGTERM (e.g. systemd stop) or Ctrl-C.
    def _shutdown(signum, frame):  # noqa: ANN001
        logger.info("Received signal %s — shutting down scheduler...", signum)
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(
        "Scheduler started. Cron='%s' TZ='%s' MisfireGrace=%ds",
        SCHEDULER_CRON_EXPRESSION,
        SCHEDULER_TIMEZONE,
        SCHEDULER_MISFIRE_GRACE_SECONDS,
    )
    logger.info("Next run time: %s", scheduler.get_jobs()[0].next_run_time)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    start()

