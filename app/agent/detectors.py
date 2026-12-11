"""Deterministic anomaly rules. These decide WHAT is wrong; the model explains it.

Keeping detection out of the model means a missed alert is a code bug with a
test, not a prompt that "usually" works. Each rule encodes an incident or a
failure mode this bot has actually had or is designed against.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

STALE_PRICE_S = 120          # protect loop must see fresh prices on open positions
STUCK_ORDER_S = 600
HEARTBEAT_STALE_S = 300
REJECTION_SPIKE = 10         # same reason, 24h


@dataclass(frozen=True)
class Finding:
    id: str
    code: str
    severity: str            # CRITICAL | WARNING | INFO
    title: str
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect(data: dict[str, dict[str, Any]]) -> list[Finding]:
    out: list[Finding] = []
    rt = data.get("get_runtime_state", {})
    if rt.get("emergency_stop"):
        out.append(Finding("rt-estop", "EMERGENCY_STOP_ACTIVE", "CRITICAL", "Emergency stop is engaged",
                           {"emergency_stop_reason": rt.get("emergency_stop_reason")}))
    if rt.get("reconciliation_required"):
        out.append(Finding("rt-recon", "RECONCILIATION_REQUIRED", "WARNING",
                           "Reconciliation pending; new orders blocked", {"reconciliation_required": True}))
    hb = rt.get("heartbeat_age_s")
    if rt.get("state") == "RUNNING" and hb is not None and hb > HEARTBEAT_STALE_S:
        out.append(Finding("rt-heartbeat", "HEARTBEAT_STALE", "CRITICAL",
                           "Engine reports RUNNING but heartbeat is stale", {"heartbeat_age_s": hb}))

    for p in data.get("get_open_positions", {}).get("positions", []):
        age = p.get("price_age_s")
        if age is None or age > STALE_PRICE_S:
            out.append(Finding(f"pos-{p['id']}-stale", "STALE_PRICE_OPEN_POSITION", "CRITICAL",
                               f"{p['symbol']} open position managed on an old price",
                               {"symbol": p["symbol"], "price_age_s": age}))

    for o in data.get("get_active_orders", {}).get("orders", []):
        if o["status"] in ("unknown", "reconciling") or (o.get("age_s") or 0) > STUCK_ORDER_S:
            out.append(Finding(f"ord-{o['id']}-stuck", "STUCK_ORDER", "CRITICAL" if o["status"] == "unknown" else "WARNING",
                               f"{o['symbol']} {o['side']} order not settled",
                               {"symbol": o["symbol"], "status": o["status"], "age_s": o.get("age_s")}))

    for reason, n in data.get("get_risk_rejections", {}).get("by_reason", {}).items():
        if n >= REJECTION_SPIKE:
            out.append(Finding(f"rej-{reason}", "REJECTION_SPIKE", "WARNING",
                               f"{n} entries rejected for {reason} in 24h", {"reason": reason, "count": n}))

    pnl = data.get("get_daily_pnl", {})
    if pnl.get("daily_loss_limit_hit"):
        out.append(Finding("pnl-limit", "DAILY_LOSS_LIMIT_HIT", "WARNING", "Daily loss limit reached",
                           {"realized_net_pnl": pnl.get("realized_net_pnl")}))
    return out
