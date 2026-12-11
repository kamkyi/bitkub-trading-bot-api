# Bitkub API integration notes

What this bot actually calls, what is verified, and what is **not**.

> **Scope rule.** Nothing in this integration can withdraw funds. There is no
> withdrawal method on any exchange interface in `app/exchanges/base.py`, and no
> withdrawal endpoint is called anywhere in the codebase. The API key this bot
> uses should have withdrawal permission disabled at Bitkub wherever that
> permission control is available.

---

## 1. Endpoints used

### Public market data (no authentication)

| Method | Path | Used for |
| --- | --- | --- |
| GET | `/api/v3/servertime` | Clock-offset measurement before signing |
| GET | `/api/v3/market/symbols` | Market catalogue |
| GET | `/api/v3/market/ticker` | Last price, 24h change, 24h volume |
| GET | `/api/v3/market/depth` | Order book, for spread and liquidity checks |
| GET | `/tradingview/history` | OHLCV candle history |
| WSS | `wss://api.bitkub.com/websocket-api/{streams}` | Live ticker stream |

### Private, signed

| Method | Path | Used for |
| --- | --- | --- |
| GET | `/api/v4/wallet/balances` | Account balances |
| GET | `/api/v3/market/my-open-orders` | Open-order reconciliation |
| GET | `/api/v3/market/my-order-history` | Fill reconciliation |
| GET | `/api/v3/market/order-info` | Status of a specific order |
| POST | `/api/v3/market/place-bid` | Buy — **live mode only** |
| POST | `/api/v3/market/place-ask` | Sell — **live mode only** |
| POST | `/api/v3/market/cancel-order` | Cancel — **live mode only** |

Every one of the three order-mutating calls goes through the live-trading guard
(`app/services/live_guard.py`) before the HTTP request is constructed. The
trading client refuses to be built without a guard callable
(`BitkubTradingClient was constructed without a live-trading guard. Refusing to
trade.`).

---

## 2. Request signing

Per the official documentation, the signature payload is:

```
timestamp_ms + HTTP_METHOD + path_with_query + request_body
```

HMAC-SHA256 with the API secret, hex-encoded, sent as:

```
X-BTK-APIKEY:    <api key>
X-BTK-TIMESTAMP: <milliseconds>
X-BTK-SIGN:      <hex digest>
```

Documented examples this implementation is checked against:

```
1699381086593GET/api/v3/market/my-order-history?sym=BTC_THB
1699376552354POST/api/v3/market/place-bid{"sym":"thb_btc","amt":1000,"rat":10,"typ":"limit"}
```

The body must be signed **exactly as sent** — the same serialised string is both
signed and transmitted, never re-serialised, since key order and whitespace
change the digest.

`SignedRequest.redacted()` exists so a request can be logged without its key,
signature or body. Raw headers are never logged.

---

## 3. ⚠️ Symbol ordering — the one genuinely ambiguous area

Bitkub's current official docs are explicitly inconsistent between the
place-bid parameter specification and example:

| Endpoint | Documented example | Ordering |
| --- | --- | --- |
| `GET /api/v3/market/symbols` | `"symbol": "BTC_THB"` | BASE_QUOTE |
| `GET /api/v3/market/ticker` | `"symbol": "ADA_THB"` | BASE_QUOTE |
| `GET /tradingview/history` | `symbol=BTC_THB` | BASE_QUOTE |
| `GET /api/v3/market/my-open-orders` | `sym=btc_thb` | BASE_QUOTE |
| `POST /api/v3/market/place-bid` | `{"sym": "thb_btc"}` | **QUOTE_BASE (legacy)** |
| `POST /api/v3/market/place-ask` | current example uses `btc_thb` | BASE_QUOTE |
| `POST /api/v3/market/cancel-order` | current example uses `btc_thb` | BASE_QUOTE |
| WebSocket stream | `market.ticker.thb_btc` | QUOTE_BASE |

### How this is handled

`app/exchanges/bitkub/symbols.py` is the **only** module that knows about this.
Internally every symbol is the canonical `BASE_QUOTE` uppercase form
(`BTC_THB`). Conversions happen at the edge:

- `to_rest_v3()` → `BTC_THB`
- `to_tradingview()` → `BTC_THB`
- `to_websocket_stream_symbol()` → `thb_btc`
- `to_private_body()` → **configurable**

### UNVERIFIED: `BITKUB_PRIVATE_SYMBOL_FORMAT`

The ordering used in **private trading request bodies** is exposed as an
environment setting because the current place-bid parameter specification says
`btc_thb` while its example still uses `thb_btc`:

```bash
BITKUB_PRIVATE_SYMBOL_FORMAT=base_quote   # BTC_THB  (default; the documented destination)
BITKUB_PRIVATE_SYMBOL_FORMAT=quote_base   # THB_BTC  (the documented legacy example)
```

**This has not been verified against a live order**, because verifying it
requires placing a real order with real funds. It affects live trading only —
paper trading never sends a private body.

**Before enabling live trading you must verify this yourself**, using the
smallest order the exchange permits, and confirm the resulting fill is on the
market you intended. If Bitkub rejects the order with a symbol error, flip the
setting and restart.

---

## 4. Deprecations tracked

- **v3 wallet endpoints.** `/api/v3/market/wallet` and `/api/v3/market/balances`
  were removed on **2026-05-26**. This bot uses `GET /api/v4/wallet/balances`
  and does not fall back to the v3 paths.
- **Public trade WebSocket.** `market.trade.<symbol>` closed on **2026-05-18**.
  This bot does not use it; it uses the still-documented `market.ticker.<symbol>`
  stream and ignores trade-stream messages.

---

## 5. Response envelopes

Three shapes are in circulation, so `_unwrap()` in `client.py` handles all three:

| Shape | Example | Where |
| --- | --- | --- |
| v3 envelope | `{"error": 0, "result": {...}}` | most v3 endpoints |
| v4 envelope | `{"code": 0, "data": {...}}` | v4 wallet |
| bare | `[...]` or `1699381086593` | `/api/v3/market/ticker`, `/api/v3/servertime` |

A non-zero `error`/`code` is mapped to a typed exception
(`ExchangeAuthError`, `ExchangeRateLimitError`, `ExchangeUnavailableError`,
`ExchangeResponseError`) so that callers can fail closed on the right condition
rather than string-matching a message.

---

## 6. Rate limits

`app/exchanges/bitkub/ratelimit.py` holds a token bucket per endpoint, seeded
from the documented per-endpoint limits, and deliberately runs **below** them.
The live values are visible on the System page of the dashboard.

If a `429`-equivalent is returned, the client raises `ExchangeRateLimitError`.
Order **placement** is retried with `retry=False` — a placement is never
automatically retried, because a retried placement risks a duplicate position.

---

## 7. Order status is provisional at placement

A successful `place-bid`/`place-ask` response is recorded as `SUBMITTED`, never
as `FILLED`. The true fill state comes only from `order-info` /
`my-order-history` during reconciliation. Treating a placement acknowledgement
as a fill would mis-state the position size, which is exactly the kind of state
error that leads to unmanaged risk.

---

## 8. Things deliberately NOT implemented

| Not implemented | Why |
| --- | --- |
| Crypto or fiat withdrawals | Out of scope by design. No interface method exists. |
| Deposit address generation | Not needed to trade; expands the blast radius of a key leak. |
| Margin, futures, or leverage | Out of scope. Spot only. |
| Sub-account management | Not needed. |
| Any endpoint that moves funds off the exchange | Same reason as withdrawals. |

---

## 9. What to verify before enabling live trading

1. `BITKUB_PRIVATE_SYMBOL_FORMAT` — see §3. **Unverified.**
2. Minimum order size and price/quantity precision per market, against
   `/api/v3/market/symbols`, using the smallest possible real order.
   What the bot currently relies on (see `app/services/market_rules.py`):
   - `min_quote_size` — minimum order value in THB, enforced on every buy.
     Observed: 10 for BTC/ETH/KUB, **200 for PEPE**. Entries below it are refused.
   - `quote_quantity_scale` — THB decimals; buy amounts are floored to it.
   - `base_quantity_scale` — base-asset decimals; sell quantities are floored
     to it (8 for BTC, 1 for PEPE). **Unverified** that this is the field the
     order endpoint validates against.
   - `freeze_buy` / `freeze_sell` / `status` — any freeze, or a non-active
     status, blocks new entries.
   - **`quantity_step` is deliberately NOT enforced.** For BTC_THB it reads
     `"1"` with `quantity_scale: 0`, which contradicts `base_quantity_scale: 8`
     and routine fractional-BTC trading. Enforcing it would floor a normal sell
     to zero and make exits impossible. Confirm its meaning before using it.
   - In LIVE, missing `min_quote_size`, `base_quantity_scale` or freeze flags
     block new entries (no guessing).
3. That your API key has **withdrawal permission disabled**.
4. That the reported fee rate matches your account's actual tier — the default
   `0.0025` is the standard published rate, not necessarily yours.
5. That the server clock offset reported on the System page stays small; a large
   offset causes signature rejections.
