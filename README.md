# bitkub-trading-bot-api

FastAPI backend for the Bitkub automated trading system.

**Paper trading is the default. Live trading is impossible unless it is
explicitly enabled in the server environment.**

---

## The safety model

The core rule is that trading decisions and trading *authority* are separate
concerns, implemented in separate modules, and the strategy layer has no way to
reach the exchange:

```
Strategy          proposes    →  a scored signal, with reasons and risks
Allocation        advises     →  suggested size, never binding
Risk Manager      authorises  →  approve / reject, fail-closed
Order Manager     executes    →  idempotency, locking, persistence
Exchange Executor places      →  paper simulator, or live client behind the guard
```

`app/services/strategy/` contains no import of any execution or exchange module.
A strategy cannot place an order even by accident.

### Fail closed

Every risk and guard path is wrapped so that an exception becomes a **rejection**,
never an approval. If market data is stale, the exchange is unreachable, the
balance is unknown, Redis is down, the database cannot safely persist an order,
or state is inconsistent — **no trade is placed**. Zero trades is a valid
outcome.

### The live-trading guard

`app/services/live_guard.py` evaluates nine independent conditions and reports
**all** blockers rather than the first one. Live orders require every one to
pass:

1. `TRADING_MODE=live`
2. `LIVE_TRADING_ENABLED=true`
3. API key **and** secret configured
4. The JWT secret is not a placeholder
5. Bot state accepts new orders
6. Emergency stop not engaged
7. Reconciliation not pending
8. Post-restart live-resume confirmation given (when required)
9. Trading enabled in runtime settings

`app/exchanges/bitkub/trading.py` refuses to be constructed without a guard
callable, and awaits it before every single placement.

### Secrets

Never logged, never returned by an API endpoint, never sent to the frontend.
`app/core/logging.py` redacts sensitive keys and `Authorization`-style schemes
from every log line, JSON and console alike. The settings endpoint reports only
*whether* credentials are configured, never their value.

---

## Configuration: two layers

| Layer | Where | Changing it needs | Examples |
| --- | --- | --- | --- |
| **Environment** | `.env`, read at boot | shell access + restart | `TRADING_MODE`, `LIVE_TRADING_ENABLED`, `BITKUB_API_SECRET`, `JWT_SECRET` |
| **Runtime settings** | `bot_settings` table | authenticated API call | position sizing, stops, daily limits, watchlist |

Safety switches are deliberately in the layer that a browser cannot reach.

---

## Running

Normally you run this via the root `docker-compose.yml`. Standalone:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
alembic upgrade head
uvicorn app.main:app --reload
```

`entrypoint.sh` (used in Docker) waits for Postgres, runs `alembic upgrade head`
behind a Postgres advisory lock so concurrent starts cannot race, then execs
uvicorn.

### Tests

```bash
pytest                       # 308 tests, SQLite-backed, no network
ruff check app tests
```

### Migrations

```bash
alembic revision --autogenerate -m "description"
alembic upgrade head
alembic check                # fails if models and migrations have drifted
```

---

## Layout

```
app/
  core/        config, enums, errors, logging (with redaction), security
  db/          SQLAlchemy 2.x models, session helpers, Decimal money type
  schemas/     Pydantic validation, incl. cross-field settings validation
  exchanges/   abstract interfaces + the Bitkub implementation
    bitkub/    symbols, auth/signing, HTTP client, public, account, trading, ws
  indicators/  EMA/RSI/MACD/ATR/volume — Wilder's smoothing, floats are fine here
  services/
    live_guard.py       the single gate for real-money orders
    risk_manager.py     authorises or rejects; the only module that may approve
    order_manager.py    idempotency, per-symbol Redis locks, persistence
    position_manager.py stops, trailing, breakeven, partial take-profit
    execution/          paper simulator, live executor, mode factory
    ...
  api/routes/  the HTTP surface (49 endpoints)
  runtime/     the scan/trade engine loop and websocket supervisor
```

### Conventions that matter

- **Money is `Decimal`, always.** `Numeric(30, 12)` in Postgres, serialised to
  JSON as a **string**. Floats appear only inside indicator maths, never in a
  balance, price, size or P&L.
- **Idempotency has two layers.** A Redis fast path, plus a `UNIQUE` constraint
  on `orders.idempotency_key` as the backstop. If Redis is unavailable, trading
  stops rather than risking a duplicate order.
- **Locks are required, not best-effort.** Per-symbol Redis locks are acquired
  with `required=True`; failing to acquire blocks the trade.
- **Order placement is never retried.** A retried placement can duplicate a
  position.

---

## Exchange integration

See [`docs/BITKUB_API.md`](docs/BITKUB_API.md) for the endpoints used, the
signing scheme, the response envelopes, and — importantly — the **unverified**
private-body symbol ordering that must be confirmed before live trading.

**No withdrawal capability exists in this codebase.** There is no withdrawal
method on any exchange interface.
# bitkub-trading-bot-api
