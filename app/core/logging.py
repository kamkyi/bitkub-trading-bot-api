"""Structured JSON logging with hard redaction of anything credential-shaped.

Redaction happens at the formatter, i.e. the last possible moment, so it also
covers third-party libraries and accidental ``repr()`` of a config object. It
is deliberately paranoid: a false positive costs a readable log line, a false
negative leaks an API secret into a log aggregator forever.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from app.core.config import settings

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

# Keys whose *values* are never allowed to reach a log sink.
SENSITIVE_KEYS = {
    "api_secret",
    "api_key",
    "apikey",
    "authorization",
    "bitkub_api_key",
    "bitkub_api_secret",
    "cookie",
    "csrf",
    "jwt",
    "jwt_secret",
    "password",
    "passwd",
    "postgres_password",
    "pwd",
    "secret",
    "set-cookie",
    "sign",
    "signature",
    "token",
    "x-btk-apikey",
    "x-btk-sign",
    "x-csrf-token",
}

REDACTED = "***REDACTED***"

# Catches `secret=abc`, `"api_key": "abc"` and `Authorization: Bearer abc`
# inside free-form message strings.
#
# ORDER MATTERS. The scheme pattern must run first: otherwise the key/value
# pattern matches `Authorization: Bearer <token>`, treats the *scheme word* as
# the value, redacts only "Bearer", and leaves the token in the log.
_SCHEME_PATTERN = re.compile(r"(?i)\b(bearer|basic|token)\s+([A-Za-z0-9._~+/=\-]{4,})")
_KEY_VALUE_PATTERN = re.compile(
    r"(?i)\b(" + "|".join(re.escape(k) for k in sorted(SENSITIVE_KEYS)) + r")\b"
    r"(\"?\s*[:=]\s*\"?)([^\s,;}\"']+)"
)


def redact_text(text: str) -> str:
    text = _SCHEME_PATTERN.sub(lambda m: f"{m.group(1)} {REDACTED}", text)
    return _KEY_VALUE_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


def redact_value(value: Any, _depth: int = 0) -> Any:
    """Recursively redact sensitive keys in mappings and sequences."""
    if _depth > 8:
        return "<max-depth>"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if key.lower().replace("-", "_") in SENSITIVE_KEYS or key.lower() in SENSITIVE_KEYS:
                out[key] = REDACTED
            else:
                out[key] = redact_value(v, _depth + 1)
        return out
    if isinstance(value, (list, tuple, set)):
        return [redact_value(v, _depth + 1) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


_RESERVED = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info",
    "thread", "threadName", "taskName",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }
        rid = _request_id.get()
        if rid:
            payload["request_id"] = rid
        extras = {k: v for k, v in record.__dict__.items() if k not in _RESERVED and not k.startswith("_")}
        if extras:
            payload["context"] = redact_value(extras)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        try:
            return json.dumps(payload, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            return json.dumps({"ts": payload["ts"], "level": payload["level"],
                               "logger": payload["logger"], "message": payload["message"]})


class ConsoleFormatter(logging.Formatter):
    """Human-readable formatter for local development. Still redacts."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).strftime("%H:%M:%S")
        base = f"{ts} {record.levelname:<8} {record.name:<34} {redact_text(record.getMessage())}"
        extras = {k: v for k, v in record.__dict__.items() if k not in _RESERVED and not k.startswith("_")}
        if extras:
            base += "  " + json.dumps(redact_value(extras), default=str)
        if record.exc_info:
            base += "\n" + redact_text(self.formatException(record.exc_info))
        return base


def set_request_id(value: str | None) -> None:
    _request_id.set(value)


def configure_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if settings.app_env != "development" else ConsoleFormatter())
    root.addHandler(handler)
    root.setLevel(settings.log_level)

    # Uvicorn duplicates records through its own handlers; route them to ours.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
