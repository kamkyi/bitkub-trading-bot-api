#!/usr/bin/env sh
# Container entrypoint.
#
# Runs database migrations before serving. `alembic upgrade head` holds a
# PostgreSQL advisory lock (see alembic/env.py), so several replicas starting
# simultaneously serialise rather than race. Nothing here ever drops or resets
# data — a failed migration aborts startup instead of "fixing" the database.
set -eu

echo "[entrypoint] waiting for database..."
python - <<'PY'
import os, sys, time
import psycopg

url = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://")
for attempt in range(1, 61):
    try:
        with psycopg.connect(url, connect_timeout=3):
            print(f"[entrypoint] database reachable after {attempt} attempt(s)")
            sys.exit(0)
    except Exception as exc:
        print(f"[entrypoint] attempt {attempt}: {type(exc).__name__}")
        time.sleep(2)
print("[entrypoint] database unreachable; aborting startup", file=sys.stderr)
sys.exit(1)
PY

echo "[entrypoint] applying database migrations..."
alembic upgrade head

echo "[entrypoint] starting API (TRADING_MODE=${TRADING_MODE:-paper}, LIVE_TRADING_ENABLED=${LIVE_TRADING_ENABLED:-false})"
exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --no-access-log \
    --proxy-headers \
    --forwarded-allow-ips '*'
