"""
dags/nse_daily_pipeline.py

Step 1.4-S7: Airflow 3 TaskFlow DAG for the NSE daily end-of-day pipeline.

Airflow version: 3.2.2 (pinned in docker/airflow/Dockerfile)
Imports:  All from airflow.sdk -- the unified public surface for DAG authoring
          in Airflow 3.  Legacy paths (airflow.decorators, airflow.models.dag,
          airflow.utils.dates) are intentionally avoided.

Schedule:  "15 16 * * 1-5"  (16:15 IST, Monday-Friday)
Timezone:  Asia/Kolkata
           Under Airflow 3s default CronTriggerTimetable, the DAG fires
           AT the cron moment, not one interval later.  Therefore:
             logical_date  = data_interval_start = 16:15 IST on the trading day
             {{ ds }}      = the YYYY-MM-DD string of that logical_date
           ANSWER: {{ ds }} IS the trading day -- not the previous day.
           (In Airflow 2 / CronDataIntervalTimetable, ds would have been the
           day BEFORE the trigger.  Airflow 3 fixes this.)

Task graph:
  check_trading_day (ShortCircuit)
       |
  +----+----------------------------------+
  T1 fetch_ohlcv  T2 fetch_fundamentals*  T3 fetch_news
  +----+----------------------------------+
       |  T4 compute_indicators (depends on T1 only)
  +----+---------------------------+
  T5 store   (trigger_rule=none_failed)
       |
  T6 update_redis

  * fetch_fundamentals runs only on Fridays; on other days @task.short_circuit
    skips it.  store uses trigger_rule="none_failed" so the Friday
    short-circuit does not block it.

T7 (on_failure_callback):
  A trailing "one_failed" alert task is intentionally NOT used.
  Reason: if any preceding leaf succeeds after the failing task retries,
  Airflow marks the whole DagRun as SUCCESS, letting the alert tasks
  "one_failed" edge stay dormant -- the alert is silently dropped.
  Using on_failure_callback in default_args fires reliably on the failing
  task itself, independent of sibling outcomes.
"""

from __future__ import annotations

import pendulum

# ---------------------------------------------------------------------------
# Airflow 3 SDK imports -- verified against apache/airflow 3.2.2 docs
# ---------------------------------------------------------------------------
from airflow.sdk import dag, task, get_current_context
from airflow.timetables.trigger import CronTriggerTimetable
from airflow.task.trigger_rule import TriggerRule  # canonical path in Airflow 3.2.2

# ---------------------------------------------------------------------------
# Project imports (src/ and config/ are bind-mounted at /opt/airflow/ inside
# the container; PYTHONPATH=/opt/airflow is set in docker-compose.yml)
# ---------------------------------------------------------------------------
from src.pipeline.extract import (
    is_trading_day,
    fetch_ohlcv_task,
    fetch_fundamentals_task,
    fetch_news_task,
)
from src.pipeline.load import (
    compute_indicators_task,
    store_task,
    update_redis_task,
)
from src.alerts.notifier import notify, format_validation_failures
from src.quality.validators import DataQualityError
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# on_failure_callback (T7)
# ---------------------------------------------------------------------------

def _on_task_failure(context: dict) -> None:
    """
    Called by Airflow when any task in the DAG fails (registered via
    default_args so every task inherits it automatically).

    Builds a subject/body from the task-instance context and calls
    notify().  notify() is guaranteed never to raise, so this callback
    is safe to call from Airflows callback infrastructure.

    For DataQualityError failures, format_validation_failures() is called
    to include a structured breakdown of which checks failed.
    """
    ti = context.get("task_instance")
    dag_run = context.get("dag_run")
    exception = context.get("exception")

    # ds from the DAG run -- logical_date formatted as YYYY-MM-DD
    ds_str: str = context.get("ds", "unknown-date")

    task_id = ti.task_id if ti else "unknown-task"
    dag_id = dag_run.dag_id if dag_run else "unknown-dag"

    subject = f"[FAILED] {dag_id} / {task_id} -- {ds_str}"

    if isinstance(exception, DataQualityError):
        # DataQualityError carries a list of ValidationResult objects
        validation_results = getattr(exception, "results", [])
        body = format_validation_failures(validation_results, ds=ds_str)
        body += f"\n\nRaw exception: {exception}"
    else:
        body = (
            f"Task {repr(task_id)} in DAG {repr(dag_id)} failed on {ds_str}.\n"
            f"Exception ({type(exception).__name__}): {exception}"
        )

    notify(subject=subject, body=body, level="error")


# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------

@dag(
    dag_id="nse_daily_pipeline",
    # CronTriggerTimetable: fires AT 16:15 IST; ds == trading day (Airflow 3).
    schedule=CronTriggerTimetable("15 16 * * 1-5", timezone="Asia/Kolkata"),
    start_date=pendulum.datetime(2026, 1, 1, tz="Asia/Kolkata"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 2,
        "retry_delay": pendulum.duration(minutes=5),
        "on_failure_callback": _on_task_failure,
    },
    tags=["nse", "daily", "eod"],
    description=(
        "NSE daily end-of-day pipeline: OHLCV, fundamentals (Fridays), news, "
        "technical indicators, DB store, Redis cache."
    ),
)
def nse_daily_pipeline():
    """
    NSE daily end-of-day pipeline DAG.

    ds ({{ ds }}) is always obtained from the Airflow context.
    Never call datetime.today() / datetime.now() inside task functions.
    """

    # ------------------------------------------------------------------
    # check_trading_day -- short-circuits the entire DAG on weekends /
    # NSE holidays.  Returns True (proceed) or False (skip downstream).
    # ------------------------------------------------------------------
    @task.short_circuit(task_id="check_trading_day")
    def check_trading_day() -> bool:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        is_open = is_trading_day(ds)
        logger.info("check_trading_day: ds=%s is_trading_day=%s", ds, is_open)
        return is_open

    # ------------------------------------------------------------------
    # T1 -- fetch_ohlcv
    # Returns: str path to data/staging/{ds}/ohlcv.parquet
    # ------------------------------------------------------------------
    @task(task_id="fetch_ohlcv")
    def fetch_ohlcv() -> str:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return fetch_ohlcv_task(ds)

    # ------------------------------------------------------------------
    # T2 -- fetch_fundamentals (Fridays only)
    # Short-circuits on non-Friday days; store uses none_failed so the
    # skip never blocks the pipeline.
    # Returns: str path OR False (short-circuit value)
    # ------------------------------------------------------------------
    @task.short_circuit(task_id="fetch_fundamentals")
    def fetch_fundamentals() -> "str | bool":
        ctx = get_current_context()
        ds: str = ctx["ds"]
        # logical_date is the trigger timestamp; .weekday() 4 == Friday
        logical_date = ctx["logical_date"]
        if logical_date.weekday() != 4:   # 0=Mon ... 4=Fri ... 6=Sun
            logger.info(
                "fetch_fundamentals: ds=%s weekday=%d -- skipping (not Friday)",
                ds, logical_date.weekday(),
            )
            return False   # short-circuit: skip this task + its dependents
        return fetch_fundamentals_task(ds)

    # ------------------------------------------------------------------
    # T3 -- fetch_news
    # Returns: str path to data/staging/{ds}/news.json
    # ------------------------------------------------------------------
    @task(task_id="fetch_news")
    def fetch_news() -> str:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return fetch_news_task(ds)

    # ------------------------------------------------------------------
    # T4 -- compute_indicators (depends only on T1 / fetch_ohlcv)
    # Returns: str path to data/staging/{ds}/indicators.parquet
    # ------------------------------------------------------------------
    @task(task_id="compute_indicators")
    def compute_indicators(_ohlcv_path: str) -> str:
        # _ohlcv_path XCom from fetch_ohlcv establishes the dependency edge.
        # The underlying function re-reads the parquet via ds from context.
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return compute_indicators_task(ds)

    # ------------------------------------------------------------------
    # T5 -- store (trigger_rule=none_failed)
    # Reads all staged parquet/json files and upserts into TimescaleDB /
    # MongoDB.  fundamentals.parquet is optional (see load.store_task).
    # trigger_rule=none_failed: proceeds even when fetch_fundamentals
    # was skipped on non-Friday days.  It WILL fail (correctly) if any
    # upstream task genuinely fails (not just skipped).
    # ------------------------------------------------------------------
    @task(task_id="store", trigger_rule=TriggerRule.NONE_FAILED)
    def store(
        _ohlcv_path: str,
        _fundamentals_path,   # str on Friday, False on other days
        _news_path: str,
        _indicators_path: str,
    ) -> dict:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return store_task(ds)

    # ------------------------------------------------------------------
    # T6 -- update_redis
    # ------------------------------------------------------------------
    @task(task_id="update_redis")
    def update_redis(_store_counts: dict) -> dict:
        ctx = get_current_context()
        ds: str = ctx["ds"]
        return update_redis_task(ds)

    # ------------------------------------------------------------------
    # Wire up the dependency graph
    # ------------------------------------------------------------------
    trading_gate = check_trading_day()

    ohlcv_path       = fetch_ohlcv()
    fundamentals_res = fetch_fundamentals()
    news_path        = fetch_news()

    # T4 depends on T1 (ohlcv must exist before computing indicators)
    indicators_path  = compute_indicators(ohlcv_path)

    # T5 depends on all fetches + indicators; trigger_rule handles T2 skip
    store_counts = store(
        _ohlcv_path=ohlcv_path,
        _fundamentals_path=fundamentals_res,
        _news_path=news_path,
        _indicators_path=indicators_path,
    )

    # T6 depends on T5
    update_redis(store_counts)

    # Enforce that check_trading_day gates all parallel fetches
    trading_gate >> [ohlcv_path, fundamentals_res, news_path]


# Instantiate the DAG (required by Airflow DAG loader)
nse_daily_pipeline()
