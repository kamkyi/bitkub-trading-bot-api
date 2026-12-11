"""Entry point: gather data, detect, ask the model, validate, persist, fall back.

Failure policy: any model, schema or grounding failure produces a DEGRADED run
whose report is built from the detectors alone. Operators always get a report;
the model never gets to be the only thing standing between an anomaly and a human.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from app.agent import detectors, llm, validator
from app.agent.schemas import Evidence, OpsReport, Proposal, ReportFinding
from app.agent.tools import TOOLS
from app.db.models import AgentRun


def collect(session: Session, mode: str, now: datetime) -> dict[str, dict[str, Any]]:
    return {name: fn(session, mode, now) for name, (fn, _d) in TOOLS.items()}


def fallback_report(findings: list[detectors.Finding]) -> OpsReport:
    status = "CRITICAL" if any(f.severity == "CRITICAL" for f in findings) else ("ATTENTION" if findings else "HEALTHY")
    return OpsReport(
        headline=f"{len(findings)} detector finding(s)" if findings else "No anomalies detected",
        overall_status=status,
        summary="Deterministic report (model analysis unavailable or rejected).",
        findings=[
            ReportFinding(
                detector_id=f.id, severity=f.severity, title=f.title, likely_cause="Not analysed.",
                evidence=[Evidence(tool="detector", field=k, value=str(v)) for k, v in f.evidence.items()]
                or [Evidence(tool="detector", field="code", value=f.code)],
                recommended_check="Review in the dashboard.",
            )
            for f in findings
        ],
        proposals=[Proposal(action="NONE", rationale="Fallback report makes no proposals.")],
    )


def run(session: Session, mode: str, *, client: llm.MessagesClient | None = None,
        trigger: str = "manual", now: datetime | None = None) -> AgentRun:
    now = now or datetime.now(UTC)
    t0 = time.monotonic()
    data = collect(session, mode, now)
    findings = detectors.detect(data)
    row = AgentRun(started_at=now, mode=mode, trigger=trigger,
                   detector_findings=[f.to_dict() for f in findings])

    try:
        result = llm.run_loop(client or llm.default_client(),
                              lambda name: data[name], [f.to_dict() for f in findings], mode)
        row.model, row.tool_calls = result.model, result.tool_calls
        row.input_tokens, row.output_tokens, row.cost_usd = result.input_tokens, result.output_tokens, result.cost_usd
        errors = validator.validate(result.report, result.tool_outputs, findings)
        if errors:
            row.status, row.validation_errors = "DEGRADED", errors
            row.degraded_reason = "report failed grounding/coverage validation"
            report = fallback_report(findings)
        else:
            row.status, report = "OK", result.report
    except Exception as exc:  # fail closed into reporting, never into acting
        row.status, row.degraded_reason = "DEGRADED", f"{type(exc).__name__}: {exc}"[:500]
        report = fallback_report(findings)

    row.report = report.model_dump()
    row.proposals_pending = any(p.action != "NONE" for p in report.proposals)
    row.latency_ms = int((time.monotonic() - t0) * 1000)
    row.finished_at = datetime.now(UTC)
    session.add(row)
    session.flush()
    return row
