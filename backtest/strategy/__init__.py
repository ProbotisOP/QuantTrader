"""Strategy package: interface, feature library, and the concrete strategies."""
from __future__ import annotations

from backtest.strategy.base import (
    BaseStrategy, Strategy, StrategySignal, available, build, register,
)

# Importing the library registers every strategy under its name.
from backtest.strategy import library as _library  # noqa: F401  (side effect)

build_strategy = build

__all__ = [
    "BaseStrategy", "Strategy", "StrategySignal",
    "available", "build", "build_strategy", "register",
]
