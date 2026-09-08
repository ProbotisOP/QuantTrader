"""Shared fixtures. All synthetic — no test in this suite needs the network."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(
    n: int = 300,
    start: str = "2026-01-01",
    freq: str = "15min",
    seed: int = 7,
    sigma: float = 40.0,
    price0: float = 100_000.0,
    drift: float = 0.0,
) -> pd.DataFrame:
    """
    Random-walk OHLCV with valid bar geometry.

    ``open`` is the previous close so bars are contiguous, and high/low bracket
    both ends, so no row can trip the loader's OHLC validation.
    """
    rng = np.random.default_rng(seed)
    close = price0 + np.cumsum(rng.normal(drift, sigma, n))
    open_ = np.r_[price0, close[:-1]]
    span = np.abs(rng.normal(0, sigma, n)) + 1.0
    high = np.maximum(open_, close) + span
    low = np.minimum(open_, close) - span
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": rng.uniform(1, 10, n)},
        index=idx,
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def long_ohlcv() -> pd.DataFrame:
    return make_ohlcv(n=1500, seed=11)


@pytest.fixture
def flat_ohlcv() -> pd.DataFrame:
    """Zero volatility — every indicator degenerates. Nothing may crash."""
    n = 120
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0},
        index=idx,
    )
