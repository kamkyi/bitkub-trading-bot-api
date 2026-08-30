# syntax=docker/dockerfile:1
#
# Backend image.
# - multi-stage so build tooling never ships to production
# - non-root runtime user
# - NO secrets are baked in: no ARG, no COPY of .env. Configuration arrives at
#   runtime through the environment only.

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-dev.txt ./
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt \
    # The dev tools ship too, on purpose: the operating procedure for this
    # system is to run `docker compose exec backend pytest` against the exact
    # image that is serving, rather than against a separately-built one that
    # might differ. They add test/lint tooling only -- no service, no port, no
    # credential -- and nothing in the runtime imports them.
    && /opt/venv/bin/pip install -r requirements-dev.txt


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 bot \
    && useradd --system --uid 1001 --gid bot --home /app --shell /usr/sbin/nologin bot

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

COPY --chown=bot:bot alembic.ini pyproject.toml entrypoint.sh ./
COPY --chown=bot:bot alembic ./alembic
COPY --chown=bot:bot app ./app
COPY --chown=bot:bot tests ./tests

RUN chmod +x /app/entrypoint.sh && mkdir -p /app/exports && chown bot:bot /app/exports

USER bot

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health/live', timeout=5).status==200 else 1)"

ENTRYPOINT ["/app/entrypoint.sh"]
