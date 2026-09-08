"""
Indicator maths checked against values worked out by hand, not against the
implementation itself. A test that recomputes the code under test proves nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.volatility_derivative import _ema, _rolling_max, _rolling_min, _sma


def test_sma_matches_hand_computed_window():
    src = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    out = _sma(src, 3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    # (1+2+3)/3, (2+3+4)/3, (3+4+5)/3, (4+5+6)/3
    assert out[2] == pytest.approx(2.0)
    assert out[3] == pytest.approx(3.0)
    assert out[4] == pytest.approx(4.0)
    assert out[5] == pytest.approx(5.0)


def test_sma_of_a_constant_is_that_constant():
    src = np.full(20, 7.5)
    out = _sma(src, 5)
    assert out[4:] == pytest.approx(np.full(16, 7.5))


def test_ema_seeds_with_an_sma_then_applies_the_recurrence():
    """TradingView's ta.ema seeding: first value is the SMA of the first `length`."""
    src = np.array([1, 2, 3, 4, 5, 6, 7], dtype=float)
    out = _ema(src, 3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == pytest.approx(2.0)                    # SMA(1,2,3)
    k = 2.0 / (3 + 1)                                       # 0.5
    assert out[3] == pytest.approx(4 * k + 2.0 * (1 - k))    # 3.0
    assert out[4] == pytest.approx(5 * k + 3.0 * (1 - k))    # 4.0
    assert out[5] == pytest.approx(6 * k + 4.0 * (1 - k))    # 5.0


def test_ema_of_a_constant_is_that_constant():
    src = np.full(50, 3.25)
    out = _ema(src, 10)
    assert out[9:] == pytest.approx(np.full(41, 3.25))


def test_ema_returns_all_nan_when_history_is_shorter_than_the_period():
    assert np.isnan(_ema(np.arange(5, dtype=float), 10)).all()


def test_ema_skips_leading_nans_before_seeding():
    src = np.array([np.nan, np.nan, 1, 2, 3, 4], dtype=float)
    out = _ema(src, 3)
    assert np.isnan(out[:4]).all()
    assert out[4] == pytest.approx(2.0)                     # SMA(1,2,3) at index 4


def test_rolling_max_and_min_windows():
    src = np.array([3, 1, 4, 1, 5, 9, 2, 6], dtype=float)
    mx = _rolling_max(src, 3)
    mn = _rolling_min(src, 3)
    assert np.isnan(mx[0]) and np.isnan(mx[1])
    assert list(mx[2:]) == [4, 4, 5, 9, 9, 9]
    assert list(mn[2:]) == [1, 1, 1, 1, 2, 2]


def test_rolling_reductions_ignore_nans_but_report_all_nan_windows():
    src = np.array([1.0, np.nan, 3.0, np.nan, np.nan, np.nan], dtype=float)
    mx = _rolling_max(src, 3)
    assert mx[2] == pytest.approx(3.0)      # max(1, nan, 3)
    assert np.isnan(mx[5])                  # window is entirely NaN


def test_rolling_window_of_one_is_the_series_itself():
    src = np.array([5.0, -2.0, 7.5], dtype=float)
    assert list(_rolling_max(src, 1)) == list(src)
    assert list(_rolling_min(src, 1)) == list(src)
    assert list(_sma(src, 1)) == list(src)


def test_vectorised_rolling_matches_a_naive_loop():
    """Guards the pandas rewrite of the original hand-rolled loops."""
    rng = np.random.default_rng(1)
    src = rng.normal(size=200)
    src[::17] = np.nan
    length = 14
    for fn, red in ((_rolling_max, np.nanmax), (_rolling_min, np.nanmin),
                    (_sma, np.nanmean)):
        got = fn(src, length)
        for i in range(length - 1, len(src)):
            window = src[i - length + 1: i + 1]
            if np.all(np.isnan(window)):
                assert np.isnan(got[i])
            else:
                assert got[i] == pytest.approx(float(red(window)))
