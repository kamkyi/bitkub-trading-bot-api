"""Run the Ops Agent once against the configured database and print the report.

    python -m scripts.run_ops_agent [paper|live]
"""

from __future__ import annotations

import json
import sys

from app.agent import runner
from app.db.base import SessionLocal

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "paper"
    with SessionLocal() as session:
        row = runner.run(session, mode, trigger="cli")
        session.commit()
        print(json.dumps({"run_id": row.id, "status": row.status, "degraded_reason": row.degraded_reason,
                          "cost_usd": float(row.cost_usd), "latency_ms": row.latency_ms,
                          "report": row.report}, indent=2, default=str))
