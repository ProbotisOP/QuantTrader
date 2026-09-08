"""
Feature library: causality and correctness.

The causality test is the important one. Every strategy relies on
``features.*`` element ``i`` depending only on rows ``<= i``; if that breaks, the
single-pass backtest silently starts reading the future.
"""
from __future__ import annotations

import numpy as np
import pytest

from backtest.strategy import features as F
from tests.conftest import make_ohlcv

CAUSAL_1ARG = [
    ("sma", lambda s: F.sma(s, 10)),
    ("ema", lambda s: F.ema(s, 10)),
    ("rma", lambda s: F.rma(s, 10)),
    ("stdev", lambda s: F.stdev(s, 10)),
    ("rsi", lambda s: F.rsi(s, 14)),
    ("zscore", lambda s: F.zscore(s, 20)),
    ("log_returns", lambda s: F.log_returns(s)),
    ("realized_vol", lambda s: F.realized_vol(s, 20)),
    ("bollinger_pctb", lambda s: F.bollinger_pctb(s, 20, 2.0)),
    ("percentile_rank", lambda s: F.percentile_rank(s, 30)),
]


@pytest.mark.parametrize("name,fn", CAUSAL_1ARG, ids=[n for n, _ in CAUSAL_1ARG])
def test_single_series_features_are_causal(name, fn):
    """Truncating the input must not change any earlier output value."""
    df = make_ohlcv(n=400, seed=5)
    close = df["close"].to_numpy(dtype=float)
    cut = 300
    full = np.asarray(fn(close), dtype=float)
    part = np.asarray(fn(close[:cut]), dtype=float)
    a, b = full[:cut], part
    both = ~np.isnan(a) & ~np.isnan(b)
    assert both.sum() > 20, f"{name}: too few comparable points"
    np.testing.assert_allclose(a[both], b[both], rtol=1e-9, atol=1e-9)
    # NaN placement must agree too, or the warm-up differs with series length
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))


OHLC_FEATURES = [
    ("atr", lambda h, l, c: F.atr(h, l, c, 14)),
    ("atr_pct", lambda h, l, c: F.atr_pct(h, l, c, 14)),
    ("true_range", lambda h, l, c: F.true_range(h, l, c)),
    ("adx", lambda h, l, c: F.adx(h, l, c, 14)[0]),
    ("keltner_upper", lambda h, l, c: F.keltner(h, l, c, 20, 2.0, 14)[0]),
]


@pytest.mark.parametrize("name,fn", OHLC_FEATURES, ids=[n for n, _ in OHLC_FEATURES])
def test_ohlc_features_are_causal(name, fn):
    df = make_ohlcv(n=400, seed=6)
    h, l, c = (df[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    cut = 300
    full = np.asarray(fn(h, l, c), dtype=float)
    part = np.asarray(fn(h[:cut], l[:cut], c[:cut]), dtype=float)
    a, b = full[:cut], part
    both = ~np.isnan(a) & ~np.isnan(b)
    assert both.sum() > 20, f"{name}: too few comparable points"
    np.testing.assert_allclose(a[both], b[both], rtol=1e-9, atol=1e-9)


def test_donchian_excludes_the_current_bar():
    """
    Including the current bar makes a breakout test unsatisfiable: close can
    never exceed a channel that already contains its own high.
    """
    high = np.array([10.0, 11, 12, 13, 20], dtype=float)
    low = np.array([5.0, 6, 7, 8, 9], dtype=float)
    upper, lower, mid = F.donchian(high, low, 3)
    assert upper[4] == pytest.approx(13.0)      # max of bars 1..3, not bar 4's 20
    assert lower[4] == pytest.approx(6.0)
    assert mid[4] == pytest.approx(9.5)
    assert 20.0 > upper[4], "a breakout must be detectable"


def test_donchian_is_causal():
    df = make_ohlcv(n=300, seed=8)
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    cut = 200
    fu, fl, _ = F.donchian(h, l, 20)
    pu, pl, _ = F.donchian(h[:cut], l[:cut], 20)
    both = ~np.isnan(fu[:cut]) & ~np.isnan(pu)
    np.testing.assert_allclose(fu[:cut][both], pu[both])
    np.testing.assert_allclose(fl[:cut][both], pl[both])


# ── Correctness against hand-computed values ──────────────────────────────────

def test_rma_uses_wilder_alpha_not_the_ema_alpha():
    """
    RSI/ATR/ADX need alpha = 1/length. The Pine executor uses 2/(length+1) for
    these, which is why pasted TradingView scripts disagree with TradingView.
    """
    src = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    r = F.rma(src, 3)
    e = F.ema(src, 3)
    assert r[2] == pytest.approx(2.0) and e[2] == pytest.approx(2.0)   # same seed
    assert r[3] == pytest.approx(2.0 + (1 / 3) * (4 - 2.0))            # 2.6667
    assert e[3] == pytest.approx(4 * 0.5 + 2.0 * 0.5)                  # 3.0
    assert r[3] != pytest.approx(e[3])


def test_rsi_bounds_and_extremes():
    rising = np.arange(1, 60, dtype=float)
    r = F.rsi(rising, 14)
    assert r[-1] == pytest.approx(100.0)          # no losses at all
    falling = np.arange(60, 1, -1, dtype=float)
    assert F.rsi(falling, 14)[-1] == pytest.approx(0.0)
    df = make_ohlcv(n=300, seed=4)
    vals = F.rsi(df["close"].to_numpy(), 14)
    ok = vals[~np.isnan(vals)]
    assert ok.min() >= 0.0 and ok.max() <= 100.0


def test_atr_of_constant_range_bars_is_that_range():
    n = 60
    high = np.full(n, 101.0)
    low = np.full(n, 99.0)
    close = np.full(n, 100.0)
    assert F.atr(high, low, close, 14)[-1] == pytest.approx(2.0)


def test_bollinger_basis_is_the_sma_and_bands_are_symmetric():
    df = make_ohlcv(n=200, seed=2)
    c = df["close"].to_numpy()
    upper, basis, lower = F.bollinger(c, 20, 2.0)
    np.testing.assert_allclose(basis, F.sma(c, 20), equal_nan=True)
    ok = ~np.isnan(upper)
    np.testing.assert_allclose((upper - basis)[ok], (basis - lower)[ok])


def test_bollinger_pctb_matches_its_definition():
    """%B is (close - lower) / (upper - lower), i.e. 0 at the lower band, 1 at the upper."""
    df = make_ohlcv(n=200, seed=2)
    c = df["close"].to_numpy()
    upper, _basis, lower = F.bollinger(c, 20, 2.0)
    pctb = F.bollinger_pctb(c, 20, 2.0)
    ok = ~np.isnan(pctb) & (upper > lower)
    assert ok.sum() > 50
    expected = (c[ok] - lower[ok]) / (upper[ok] - lower[ok])
    np.testing.assert_allclose(pctb[ok], expected, rtol=1e-12)


def test_bollinger_pctb_is_scale_free():
    """A threshold must mean the same thing at $30k and $120k."""
    df = make_ohlcv(n=300, seed=2, price0=30_000.0, sigma=12.0)
    c = df["close"].to_numpy()
    a = F.bollinger_pctb(c, 20, 2.0)
    b = F.bollinger_pctb(c * 4.0, 20, 2.0)          # same shape, 4x the price
    ok = ~np.isnan(a) & ~np.isnan(b)
    np.testing.assert_allclose(a[ok], b[ok], rtol=1e-9)


def test_percentile_rank_is_bounded_zero_to_one():
    df = make_ohlcv(n=300, seed=9)
    pr = F.percentile_rank(df["close"].to_numpy(), 50)
    ok = pr[~np.isnan(pr)]
    assert ok.size > 0 and ok.min() >= 0.0 and ok.max() <= 1.0


def test_adx_is_bounded_and_di_lines_are_non_negative():
    df = make_ohlcv(n=400, seed=12)
    a, p, m = F.adx(df["high"].to_numpy(), df["low"].to_numpy(),
                    df["close"].to_numpy(), 14)
    for arr in (a, p, m):
        ok = arr[~np.isnan(arr)]
        assert ok.size > 0
        assert ok.min() >= 0.0 and ok.max() <= 100.0


def test_crossover_and_crossunder_detect_only_the_crossing_bar():
    a = np.array([1.0, 1, 3, 4, 1, 0])
    b = np.array([2.0, 2, 2, 2, 2, 2])
    assert list(F.crossover(a, b)) == [False, False, True, False, False, False]
    assert list(F.crossunder(a, b)) == [False, False, False, False, True, False]


def test_a_touch_does_not_count_as_a_cross_until_it_completes():
    """
    Convention: strict on the current bar, non-strict on the previous one. A bar
    that lands exactly on the level has not crossed; the cross fires when price
    actually gets to the other side. Pinned because the alternative convention
    double-counts a touch-and-bounce as two crossings.
    """
    a = np.array([1.0, 2.0, 3.0])       # equals b on bar 1, above on bar 2
    b = np.array([2.0, 2.0, 2.0])
    assert list(F.crossover(a, b)) == [False, False, True]

    a2 = np.array([3.0, 2.0, 1.0])      # equals b on bar 1, below on bar 2
    assert list(F.crossunder(a2, b)) == [False, False, True]


def test_crossover_never_fires_on_the_first_bar():
    """There is no previous bar to compare against."""
    assert F.crossover(np.array([5.0, 1.0]), np.array([1.0, 5.0]))[0] == False
    assert F.crossunder(np.array([1.0, 5.0]), np.array([5.0, 1.0]))[0] == False


def test_smoothers_survive_leading_nans():
    """Recursive smoothers are usually fed another indicator's NaN-prefixed output."""
    src = np.r_[np.full(25, np.nan), np.arange(1, 41, dtype=float)]
    for fn in (F.ema, F.rma):
        out = fn(src, 10)
        assert not np.isnan(out[-1]), "leading NaNs blanked the whole series"


@pytest.mark.parametrize("length", [0, -3])
def test_non_positive_lengths_return_all_nan(length):
    src = np.arange(1, 40, dtype=float)
    for fn in (F.sma, F.ema, F.rma, F.stdev):
        out = np.asarray(fn(src, length), dtype=float)
        assert len(out) == len(src) and np.isnan(out).all()
