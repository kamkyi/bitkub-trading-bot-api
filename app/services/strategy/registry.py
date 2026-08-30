"""Strategy registry.

Strategies are looked up by name from runtime settings, so adding one is a
matter of registering it here — no changes to the scanner, risk manager or
backtester. The backtester resolves through this same registry, which is what
guarantees a backtest exercises the identical rules as the live scanner.
"""

from __future__ import annotations

from app.core.errors import NotFoundError
from app.services.strategy.base import Strategy
from app.services.strategy.multi_timeframe_momentum import MultiTimeframeMomentumStrategy

_REGISTRY: dict[str, Strategy] = {}


def register(strategy: Strategy) -> Strategy:
    _REGISTRY[strategy.name] = strategy
    return strategy


register(MultiTimeframeMomentumStrategy())


def get(name: str) -> Strategy:
    strategy = _REGISTRY.get(name)
    if strategy is None:
        raise NotFoundError(
            f"Unknown strategy '{name}'. Available: {', '.join(sorted(_REGISTRY))}",
            details={"available": sorted(_REGISTRY)},
        )
    return strategy


def available() -> list[dict[str, object]]:
    return [
        {
            "name": s.name,
            "display_name": s.display_name,
            "description": s.description,
            "required_timeframes": [tf.value for tf in s.required_timeframes],
        }
        for s in sorted(_REGISTRY.values(), key=lambda s: s.name)
    ]


def names() -> list[str]:
    return sorted(_REGISTRY)
