"""Manual tool-use loop on the Anthropic Messages API.

A manual loop (rather than a framework or the SDK tool runner) so that every
tool call is recorded, capped and attributable, and so the run can stop
cleanly into the deterministic fallback on any failure.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.agent.schemas import OpsReport
from app.agent.tools import TOOLS

MODEL = os.getenv("OPS_AGENT_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("OPS_AGENT_EFFORT", "medium")
MAX_TURNS = 8
# USD per 1M tokens (input, output). Used for the run log only.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}

SYSTEM = """You are the operations analyst for an automated crypto trading bot on the Bitkub exchange.
You have read-only tools. You cannot place, cancel or modify orders or settings; you can only report and propose.

Process:
1. Call the tools you need (usually all of them) to understand the bot's current state.
2. You are given deterministic detector findings. Every CRITICAL one must appear in your report
   with its detector_id. Explain the likely cause from the data; do not speculate beyond it.
3. Finish by calling submit_report exactly once.

Rules for evidence: each evidence item must quote a value exactly as a tool returned it,
with the tool name and field. Never compute or round numbers into evidence.
If data is missing, say so; "no issues found" is a valid report.
Proposals are suggestions for a human and are never executed automatically."""


class LLMError(RuntimeError):
    pass


class MessagesClient(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


def default_client() -> MessagesClient:
    import anthropic  # optional dependency; imported only when the agent runs live

    client = anthropic.Anthropic(timeout=60.0)

    class _Client:
        def create(self, **kwargs: Any) -> Any:
            return client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )

    return _Client()


def tool_definitions() -> list[dict[str, Any]]:
    defs: list[dict[str, Any]] = [
        {"name": name, "description": desc, "input_schema": {"type": "object", "properties": {}}}
        for name, (_fn, desc) in TOOLS.items()
    ]
    defs.append({
        "name": "submit_report",
        "description": "Submit the final operations report. Call exactly once, last.",
        "input_schema": OpsReport.model_json_schema(),
    })
    return defs


@dataclass
class LoopResult:
    report: OpsReport
    tool_outputs: dict[str, dict[str, Any]]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = MODEL

    @property
    def cost_usd(self) -> float:
        pin, pout = PRICES.get(self.model, (0.0, 0.0))
        return round(self.input_tokens * pin / 1e6 + self.output_tokens * pout / 1e6, 6)


def run_loop(client: MessagesClient, run_tool: Any, findings: list[dict[str, Any]], mode: str) -> LoopResult:
    messages: list[dict[str, Any]] = [{
        "role": "user",
        "content": f"Trading mode: {mode}.\nDetector findings (JSON):\n{json.dumps(findings, sort_keys=True)}\n"
                   "Investigate and submit the report.",
    }]
    outputs: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []
    tin = tout = 0
    tools = tool_definitions()

    for _turn in range(MAX_TURNS):
        resp = client.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, tools=tools, messages=messages,
            output_config={"effort": EFFORT},
        )
        tin += getattr(resp.usage, "input_tokens", 0) or 0
        tout += getattr(resp.usage, "output_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            raise LLMError("model refused")
        if resp.stop_reason != "tool_use":
            raise LLMError(f"model stopped without submitting a report ({resp.stop_reason})")

        messages.append({"role": "assistant", "content": resp.content})
        results: list[dict[str, Any]] = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            if block.name == "submit_report":
                try:
                    report = OpsReport.model_validate(block.input)
                except Exception as exc:  # pydantic.ValidationError
                    raise LLMError(f"report failed schema validation: {exc}") from exc
                return LoopResult(report, outputs, calls, tin, tout, getattr(resp, "model", MODEL) or MODEL)
            if block.name not in TOOLS:
                results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                "content": f"unknown tool {block.name}"})
                continue
            out = run_tool(block.name)
            outputs[block.name] = out
            calls.append({"tool": block.name})
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(out, sort_keys=True, default=str)})
        messages.append({"role": "user", "content": results})

    raise LLMError(f"no report after {MAX_TURNS} turns")
