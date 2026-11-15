# Pipeline Runbook — StockX End-of-Day Pipeline

This runbook covers operational procedures for managing the `nse_daily_pipeline` DAG and its supporting Docker stack.

---

## 1. Stack Management

All commands run from the repository root (`/home/darkknight007/Documents/StockX`).

```bash
# Start all services in the background (build images if Dockerfile/deps changed)
docker compose up -d --build

# Verify stack health (all services, DB connections, DAG registration)
./scripts/stack_health.sh

# Stop all services (preserves named volumes: database, mongo, redis data)
docker compose down

# Stop without removing containers
docker compose stop

# Restart a specific service
docker compose restart <service_name>   # e.g. airflow-scheduler, redis
```

---

## 2. Triggering Pipeline Runs

```bash
# Trigger an ad-hoc run for the current logical date
docker compose exec airflow-scheduler airflow dags trigger nse_daily_pipeline

# Trigger an ad-hoc run for a specific target trading date (YYYY-MM-DD)
docker compose exec airflow-scheduler airflow dags trigger \
  --logical-date 2026-11-06 nse_daily_pipeline

# Test run locally in the terminal (runs tasks sequentially; ideal for debugging)
docker compose exec airflow-scheduler airflow dags test nse_daily_pipeline 2026-11-06
```

---

## 3. Clear and Rerun ONE Failed Task

When a single task fails (e.g. `update_redis` failed because Redis was down, or `fetch_news` had transient network error), clear **only** that task instance so upstream completed tasks do **not** rerun.

### CLI
```bash
# Clear ONLY update_redis for a specific date (omitting -u and -d avoids upstream/downstream)
docker compose exec airflow-scheduler airflow tasks clear \
  -t "^update_redis$" \
  -s 2026-11-06 \
  -e 2026-11-06 \
  -y \
  nse_daily_pipeline

# Or clear all failed instances of update_redis across runs
docker compose exec airflow-scheduler airflow tasks clear \
  -t "^update_redis$" \
  -f \
  -y \
  nse_daily_pipeline
```

### UI
1. Open the Airflow Web UI at `http://localhost:8080`.
2. Navigate to **DAGs** -> **`nse_daily_pipeline`** -> **Grid** or **Graph** view.
3. Click directly on the red/failed task box (e.g. `update_redis`).
4. In the side drawer, click **Clear task instance** (or **Clear** button).
5. **Crucial**: Ensure **Past**, **Future**, **Upstream**, and **Downstream** are all **unchecked**. Only the targeted task must be selected.
6. Click **Clear**. The scheduler will requeue and rerun only that task.

---

## 4. Log Locations & Troubleshooting

| Log Type | Location | Access Command |
|---|---|---|
| **Container / Service Logs** | Docker stdout/stderr | `docker compose logs -f <service>` (e.g. `airflow-scheduler`, `airflow-api-server`) |
| **Airflow Task Logs (Disk)** | `./logs/dag_id=.../run_id=.../task_id=.../` | `tail -f logs/dag_id=nse_daily_pipeline/.../attempt=1.log` |
| **Airflow Task Logs (UI)** | Web UI Task Modal | Click task in Grid -> **Log** tab |
| **Application & Pipeline Logs** | `./logs/` and container stdout | Captured via `src/utils/logger.py` |
| **Staging Data Files** | `./data/staging/{ds}/` | `ls -la data/staging/2026-11-06/` (`ohlcv.parquet`, `news.json`, etc.) |

---

## 5. Backfilling Missed Days

To backfill a single missed date or a historical date range:

```bash
# Option A: Trigger single missed trading day
docker compose exec airflow-scheduler airflow dags trigger \
  --logical-date 2026-11-03 nse_daily_pipeline

# Option B: Run Airflow 3 backfill command for a date range
docker compose exec airflow-scheduler airflow backfill create \
  --dag-id nse_daily_pipeline \
  --from-date 2026-11-01 \
  --to-date 2026-11-07 \
  --max-active-runs 1

# Option C: Direct CLI execution (bypasses scheduler loop)
docker compose exec airflow-scheduler airflow dags test nse_daily_pipeline 2026-11-03
```
*Note: Pipeline writes are idempotent (UPSERTs on primary keys); rerunning existing dates updates records safely without duplicates.*

