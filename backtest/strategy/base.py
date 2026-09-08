"""
Strategy interface.

One job per object: turn bars into signals. Sizing, stops, costs, risk limits and
accounting belong to the engine, not here — a strategy that also decides its own
position size cannot be compared against another strategy.

A strategy returns every signal it can find over the frame in one vectorised
pass. That keeps backtests O(n) and, because every indicator is causal, gives
exactly the same answer as feeding bars in one at a time. The equivalence is
asserted in ``tests/test_no_lookahead.py`` rather than assumed.

Contract:

* ``generate`` may only read rows at or before the bar it signals on.
* A signal names the bar that produced it (``signal_ts``). The engine fills at
  the NEXT bar's open. A strategy never sees or chooses its fill price.
* ``last_bar_closed=False`` means the final row is still forming and must not
  produce a signal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, runtime_checkable

import pandas as pd


@dataclass(frozen=True)
class StrategySignal:
    """One entry decision, attributed to the bar that produced it."""

    signal_ts: int                       # unix seconds, bar open time
    action: str                          # "BUY" | "SELL"
    regime: str = ""                     # free-form tag, carried onto the trade
    strength: float = 0.0                # optional conviction, for diagnostics
    sl_pct: Optional[float] = None        # per-signal stop override, % of fill
    tp_pct: Optional[float] = None        # per-signal target override, % of fill
    label: str = ""

    def __post_init__(self) -> None:
        if self.action not in ("BUY", "SELL"):
            raise ValueError(f"action must be BUY or SELL, got {self.action!r}")


@runtime_checkable
class Strategy(Protocol):
    """Anything the engine can trade."""

    name: str
    version: str

    def generate(self, df: pd.DataFrame, *, last_bar_closed: bool = False
                 ) -> list[StrategySignal]:
        ...

    def params(self) -> dict:
        """Flat, JSON-serialisable parameters, for experiment records."""
        ...


# ── Registry ──────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, Callable[..., Strategy]] = {}


def register(name: str) -> Callable[[Callable[..., Strategy]], Callable[..., Strategy]]:
    def deco(factory):
        key = name.lower()
        if key in _REGISTRY:
            raise ValueError(f"strategy {name!r} already registered")
        _REGISTRY[key] = factory
        return factory
    return deco


def build(name: str, **kwargs) -> Strategy:
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[key](**kwargs)


def available() -> list[str]:
    return sorted(_REGISTRY)


# ── Shared base ───────────────────────────────────────────────────────────────

@dataclass
class BaseStrategy:
    """
    Boilerplate every strategy needs: the closed-bar boundary and a params dump.

    ``last_closed_index`` is the whole repainting guard in one place. Subclasses
    iterate ``range(warmup, last_closed + 1)`` and cannot accidentally signal on
    a bar that has not finished.
    """

    name: str = "base"
    version: str = "0"

    def last_closed_index(self, n: int, last_bar_closed: bool) -> int:
        return (n - 1) if last_bar_closed else (n - 2)

    def params(self) -> dict:
        out = {}
        for k, v in vars(self).items():
            if k.startswith("_"):
                continue
            if isinstance(v, (int, float, str, bool, type(None))):
                out[k] = v
        return out

    def generate(self, df: pd.DataFrame, *, last_bar_closed: bool = False
                 ) -> list[StrategySignal]:
        raise NotImplementedError
