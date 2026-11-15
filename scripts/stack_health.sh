#!/usr/bin/env bash
# scripts/stack_health.sh
# Health check script for the StockX data stack and Airflow orchestrator.
# Exit code: 0 if all checks pass, 1 if any check fails.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

# Safely parse needed environment variables from .env if present
if [ -f .env ]; then
  POSTGRES_USER="${POSTGRES_USER:-$(grep -E '^POSTGRES_USER=' .env | cut -d= -f2- | tr -d '\"' | tr -d "'")}"
  POSTGRES_DB="${POSTGRES_DB:-$(grep -E '^POSTGRES_DB=' .env | cut -d= -f2- | tr -d '\"' | tr -d "'")}"
  REDIS_PASSWORD="${REDIS_PASSWORD:-$(grep -E '^REDIS_PASSWORD=' .env | cut -d= -f2- | tr -d '\"' | tr -d "'")}"
fi

FAILED=0

# Helper to report check status
report_status() {
  local status="$1"
  local name="$2"
  local msg="${3:-}"
  if [ "$status" -eq 0 ]; then
    printf "[OK]   %-45s %s\n" "${name}" "${msg}"
  else
    printf "[FAIL] %-45s %s\n" "${name}" "${msg}"
    FAILED=1
  fi
}

echo "=== StockX Stack Health Check ==="

# 1. Read service names from docker-compose.yml and check health
COMPOSE_SERVICES=$(docker compose config --services 2>/dev/null || grep -E '^[[:space:]]{2}[a-zA-Z0-9_-]+:' docker-compose.yml | tr -d ' :' | grep -v 'x-')

for svc in ${COMPOSE_SERVICES}; do
  if [ "${svc}" = "airflow-init" ]; then
    # airflow-init is a one-off database migration container
    EXIT_CODE=$(docker inspect --format='{{.State.ExitCode}}' stockx_airflow_init 2>/dev/null || echo "1")
    if [ "${EXIT_CODE}" = "0" ]; then
      report_status 0 "Service '${svc}'" "(completed successfully)"
    else
      report_status 1 "Service '${svc}'" "(exit code ${EXIT_CODE})"
    fi
  else
    HEALTH=$(docker compose ps --format '{{.Health}}' "${svc}" 2>/dev/null || echo "")
    if [ "${HEALTH}" = "healthy" ]; then
      report_status 0 "Service '${svc}'" "(healthy)"
    else
      STATE=$(docker compose ps --format '{{.State}}' "${svc}" 2>/dev/null || echo "unknown")
      report_status 1 "Service '${svc}'" "(status: ${STATE}, health: ${HEALTH:-none})"
    fi
  fi
done

# 2. TimescaleDB pg_isready
PG_USER="${POSTGRES_USER:-stockx_user}"
PG_DB="${POSTGRES_DB:-stockx_db}"
if docker compose exec -T timescaledb bash -c "pg_isready -U \"${PG_USER}\" -d \"${PG_DB}\"" >/dev/null 2>&1; then
  report_status 0 "TimescaleDB connection" "(pg_isready accepting connections)"
else
  report_status 1 "TimescaleDB connection" "(pg_isready failed)"
fi

# 3. Redis ping
REDIS_PASS="${REDIS_PASSWORD:-}"
if [ -n "${REDIS_PASS}" ]; then
  REDIS_PONG=$(docker compose exec -T redis redis-cli -a "${REDIS_PASS}" ping 2>/dev/null | tr -d '\r\n' || echo "")
else
  REDIS_PONG=$(docker compose exec -T redis redis-cli ping 2>/dev/null | tr -d '\r\n' || echo "")
fi

if [ "${REDIS_PONG}" = "PONG" ]; then
  report_status 0 "Redis connection" "(ping -> PONG)"
else
  report_status 1 "Redis connection" "(ping response: '${REDIS_PONG}')"
fi

# 4. MongoDB ping
MONGO_RES=$(docker compose exec -T mongo mongosh --quiet --eval "db.adminCommand('ping').ok" 2>/dev/null | tr -d '\r\n' || echo "0")
if [ "${MONGO_RES}" = "1" ]; then
  report_status 0 "MongoDB connection" "(adminCommand ping -> 1)"
else
  report_status 1 "MongoDB connection" "(ping failed, got: '${MONGO_RES}')"
fi

# 5. Airflow api-server /health
if docker compose exec -T airflow-api-server curl -sf http://localhost:8080/api/v2/monitor/health >/dev/null 2>&1 \
   || curl -sf http://localhost:8080/api/v2/monitor/health >/dev/null 2>&1 \
   || curl -sf http://localhost:8080/health >/dev/null 2>&1; then
  report_status 0 "Airflow api-server health" "(HTTP 200 OK)"
else
  report_status 1 "Airflow api-server health" "(endpoint unreachable or non-200)"
fi

# 6. Airflow DAG registered and unpaused
DAG_ID="nse_daily_pipeline"
DAG_JSON=$(docker compose exec -T airflow-scheduler airflow dags list --output json 2>/dev/null || echo "[]")

DAG_REGISTERED=0
DAG_UNPAUSED=0

if echo "${DAG_JSON}" | grep -q "\"dag_id\": \"${DAG_ID}\""; then
  DAG_REGISTERED=1
fi

if echo "${DAG_JSON}" | grep -q "\"is_paused\": \"False\""; then
  DAG_UNPAUSED=1
fi

if [ "${DAG_REGISTERED}" -eq 1 ] && [ "${DAG_UNPAUSED}" -eq 1 ]; then
  report_status 0 "Airflow DAG '${DAG_ID}'" "(registered & unpaused)"
elif [ "${DAG_REGISTERED}" -eq 1 ]; then
  report_status 1 "Airflow DAG '${DAG_ID}'" "(registered, but PAUSED)"
else
  report_status 1 "Airflow DAG '${DAG_ID}'" "(not found in scheduler dag list)"
fi

echo "=================================="
if [ "${FAILED}" -ne 0 ]; then
  echo "Stack health check FAILED."
  exit 1
fi

echo "All stack health checks PASSED."
exit 0
