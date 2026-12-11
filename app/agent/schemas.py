"""The only shape the model is allowed to answer in."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["CRITICAL", "WARNING", "INFO"]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(description="Name of the tool whose output contains this value.")
    field: str = Field(description="Field name in that output.")
    value: str = Field(description="The value exactly as the tool returned it.")


class ReportFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    detector_id: str | None = Field(description="Detector finding id this addresses, or null for a new observation.")
    severity: Severity
    title: str = Field(max_length=160)
    likely_cause: str = Field(max_length=600)
    evidence: list[Evidence] = Field(min_length=1)
    recommended_check: str = Field(max_length=400, description="What the operator should check or do next.")


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["REQUEST_EMERGENCY_STOP", "REVIEW_SETTING", "RUN_RECONCILIATION", "NONE"]
    rationale: str = Field(max_length=600)


class OpsReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    headline: str = Field(max_length=200)
    overall_status: Literal["HEALTHY", "ATTENTION", "CRITICAL"]
    summary: str = Field(max_length=1500)
    findings: list[ReportFinding]
    proposals: list[Proposal]
