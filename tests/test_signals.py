"""
Signal generation: the repainting guard, truncation, and degenerate inputs.

The repainting test is the regression test for the bug that made the live system
enter trades on evidence that later ceased to exist.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.volatility_derivative import _ema, _rolling_max, _rolling_min, _sma, analyse
from tests.conftest import make_ohlcv


# ── Repainting ────────────────────────────────────────────────────────────────

def _spike_last_bar(df: pd.DataFrame, magnitude: float) -> pd.DataFrame:
    """Make the final bar a large up-move, as a forming bar might look mid-flight."""
    out = df.copy()
    prev = float(out["close"].iloc[-2])
    out.iloc[-1, out.columns.get_loc("open")] = prev
    out.iloc[-1, out.columns.get_loc("close")] = prev + magnitude
    out.iloc[-1, out.columns.get_loc("high")] = prev + magnitude * 1.1
    out.iloc[-1, out.columns.get_loc("low")] = prev - 5.0
    return out


def test_confirmed_signal_is_stable_across_bar_completion():
    """
    A bar that spikes mid-flight and then closes flat must not change the
    confirmed signal or the confirmed history. This is the repainting bug.
    """
    base = make_ohlcv(n=300, seed=7)
    mid_flight = _spike_last_bar(base, magnitude=900.0)
    settled = _spike_last_bar(base, magnitude=10.0)

    a = analyse(mid_flight, include_series=False)
    b = analyse(settled, include_series=False)

    assert a["signal"] == b["signal"]
    assert a["regime"] == b["regime"]
    assert a["last_closed_ts"] == b["last_closed_ts"]
    assert len(a["signals_history"]) == len(b["signals_history"])


def test_forming_bar_read_is_separate_and_labelled():
    """The unconfirmed read must be available but never presented as the signal."""
    base = make_ohlcv(n=300, seed=7)
    df = _spike_last_bar(base, magnitude=900.0)
    r = analyse(df, include_series=False)

    assert r["provisional"] is not None
    assert "unconfirmed" in r["provisional"]["note"]
    assert r["last_bar_closed"] is False
    # the confirmed read comes from the previous bar, not the forming one
    assert r["last_closed_ts"] == int(df.index[-2].timestamp())


def test_last_bar_closed_true_allows_the_final_bar_to_signal():
    df = make_ohlcv(n=300, seed=7)
    closed = analyse(df, last_bar_closed=True, include_series=False)
    open_ = analyse(df, last_bar_closed=False, include_series=False)

    assert closed["last_closed_ts"] == int(df.index[-1].timestamp())
    assert open_["last_closed_ts"] == int(df.index[-2].timestamp())
    assert closed["provisional"] is None
    assert len(closed["signals_history"]) >= len(open_["signals_history"])


# ── Truncation ────────────────────────────────────────────────────────────────

def test_signal_history_is_not_silently_capped():
    """The old hard cap of 50 hid history from replay and from every measurement."""
    df = make_ohlcv(n=2500, seed=3, sigma=120.0)
    full = analyse(df, last_bar_closed=True, include_series=False)
    assert len(full["signals_history"]) > 50, "fixture too quiet to prove the point"

    capped = analyse(df, last_bar_closed=True, include_series=False, max_signals=50)
    assert len(capped["signals_history"]) == 50
    assert capped["signals_history"] == full["signals_history"][-50:]


def test_max_signals_zero_returns_nothing():
    df = make_ohlcv(n=600, seed=3, sigma=120.0)
    r = analyse(df, last_bar_closed=True, include_series=False, max_signals=0)
    assert r["signals_history"] == []


# ── Degenerate input ──────────────────────────────────────────────────────────

def test_empty_frame_returns_error_not_exception():
    assert "error" in analyse(pd.DataFrame())


@pytest.mark.parametrize("n", [1, 2, 3, 10, 55])
def test_short_history_is_hold_not_crash(n):
    df = make_ohlcv(n=n, seed=5)
    r = analyse(df, include_series=False)
    assert r["signal"] == "HOLD"
    assert r["signals_history"] == []


def test_flat_market_produces_no_signals(flat_ohlcv):
    """Zero volatility means zero derivative; no crash, no signal, no NaN leak."""
    r = analyse(flat_ohlcv, last_bar_closed=True, include_series=False)
    assert r["signal"] == "HOLD"
    assert r["signals_history"] == []


def test_interior_nan_does_not_poison_the_whole_series():
    """The old EMA recurrence turned one NaN into NaN for every later bar."""
    src = np.arange(1, 101, dtype=float)
    src[50] = np.nan
    out = _ema(src, 10)
    assert not np.isnan(out[-1]), "a single interior NaN must not kill the series"


@pytest.mark.parametrize("length", [0, -1, -50])
def test_non_positive_indicator_lengths_are_rejected_safely(length):
    src = np.arange(1, 51, dtype=float)
    for fn in (_ema, _sma, _rolling_max, _rolling_min):
        out = fn(src, length)
        assert len(out) == len(src)
        assert np.isnan(out).all()
