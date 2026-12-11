"""Grounding and coverage checks on the model's report.

A report is rejected if it: cites a value no tool returned, cites a tool that
was never called, invents a detector id, or omits any CRITICAL detector finding.
"""

from __future__ import annotations

from typing import Any

from app.agent.detectors import Finding
from app.agent.schemas import OpsReport


def _values(obj: Any, acc: set[str]) -> set[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            _values(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _values(v, acc)
    elif obj is not None:
        acc.add(str(obj).lower() if isinstance(obj, bool) else str(obj))
    return acc


def validate(report: OpsReport, tool_outputs: dict[str, dict[str, Any]], findings: list[Finding]) -> list[str]:
    errors: list[str] = []
    seen = {name: _values(out, set()) for name, out in tool_outputs.items()}
    known_ids = {f.id for f in findings}

    for i, f in enumerate(report.findings):
        if f.detector_id is not None and f.detector_id not in known_ids:
            errors.append(f"finding[{i}] cites unknown detector_id {f.detector_id!r}")
        for ev in f.evidence:
            if ev.tool not in seen:
                errors.append(f"finding[{i}] cites tool {ev.tool!r} that was not called")
            elif ev.value not in seen[ev.tool] and ev.value.lower() not in seen[ev.tool]:
                errors.append(f"finding[{i}] value {ev.value!r} not present in {ev.tool} output")

    covered = {f.detector_id for f in report.findings}
    for f in findings:
        if f.severity == "CRITICAL" and f.id not in covered:
            errors.append(f"CRITICAL detector finding {f.id} not addressed")

    has_critical = any(f.severity == "CRITICAL" for f in findings)
    if has_critical and report.overall_status != "CRITICAL":
        errors.append("overall_status must be CRITICAL when a CRITICAL detector fired")
    return errors
