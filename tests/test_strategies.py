"""
Strategy interface and library.

The port test is the load-bearing one: ``vol_expansion`` on the new interface
must reproduce the legacy ``analyse()`` signals exactly, otherwise the refactor
silently changed the incumbent while claiming to preserve it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from agents.volatility_derivative import analyse
from backtest.config import BacktestConfig
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.engine.backtester import Backtester
from backtest.strategy import StrategySignal, available, build_strategy
from tests.conftest import make_ohlcv
from timeutils import epoch_seconds

ALL = available()


def test_every_strategy_is_registered():
    assert set(ALL) == {"bb_fade", "donchian_break", "rsi2_pullback", "vol_expansion"}


def test_unknown_strategy_raises():
    with pytest.raises(KeyError):
        build_strategy("does_not_exist")


def test_signal_rejects_an_invalid_action():
    with pytest.raises(ValueError):
        StrategySignal(signal_ts=1, action="MAYBE")


@pytest.mark.parametrize("name", ALL)
def test_params_are_json_serialisable(name):
    import json
    p = build_strategy(name).params()
    assert isinstance(p, dict) and p
    json.loads(json.dumps(p))


# ── The port must be exact ────────────────────────────────────────────────────

def test_vol_expansion_port_reproduces_the_legacy_signals():
    df = make_ohlcv(n=1500, seed=11, sigma=90.0)
    legacy = analyse(df, last_bar_closed=True, include_series=False)["signals_history"]
    ported = build_strategy("vol_expansion").generate(df, last_bar_closed=True)
    assert len(legacy) > 20, "fixture too quiet to prove anything"
    assert {(s["signal_ts"], s["action"]) for s in legacy} == \
           {(s.signal_ts, s.action) for s in ported}


# ── Closed-bar discipline ─────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ALL)
def test_no_strategy_signals_on_the_forming_bar(name):
    df = make_ohlcv(n=900, seed=13, sigma=90.0)
    strat = build_strategy(name)
    last_ts = int(df.index[-1].timestamp())
    assert all(s.signal_ts != last_ts
               for s in strat.generate(df, last_bar_closed=False))


@pytest.mark.parametrize("name", ALL)
def test_signals_are_causal(name):
    """Truncating the frame must not change any signal that already existed."""
    df = make_ohlcv(n=1200, seed=14, sigma=90.0)
    cut = 800
    strat = build_strategy(name)
    full = strat.generate(df, last_bar_closed=True)
    part = strat.generate(df.iloc[:cut], last_bar_closed=True)
    last_ts = int(df.index[cut - 1].timestamp())
    a = [(s.signal_ts, s.action) for s in full if s.signal_ts <= last_ts]
    b = [(s.signal_ts, s.action) for s in part]
    assert a == b


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize("n", [0, 1, 2, 5, 30])
def test_short_frames_return_nothing_rather_than_crashing(name, n):
    df = make_ohlcv(n=n, seed=3) if n else pd.DataFrame()
    assert build_strategy(name).generate(df, last_bar_closed=True) == []


@pytest.mark.parametrize("name", ALL)
def test_flat_market_produces_no_signals(name, flat_ohlcv):
    assert build_strategy(name).generate(flat_ohlcv, last_bar_closed=True) == []


@pytest.mark.parametrize("name", ALL)
def test_signals_are_ordered_and_unique_per_bar(name):
    df = make_ohlcv(n=1200, seed=15, sigma=90.0)
    sigs = build_strategy(name).generate(df, last_bar_closed=True)
    ts = [s.signal_ts for s in sigs]
    assert ts == sorted(ts)
    assert len(ts) == len(set(ts)), "two signals on the same bar"


# ── Strategy-specific behaviour ───────────────────────────────────────────────

def test_rsi2_is_long_only_unless_shorts_are_enabled():
    df = make_ohlcv(n=2000, seed=16, sigma=90.0)
    long_only = build_strategy("rsi2_pullback").generate(df, last_bar_closed=True)
    assert long_only, "fixture produced no signals"
    assert {s.action for s in long_only} == {"BUY"}

    both = build_strategy("rsi2_pullback", allow_shorts=True).generate(
        df, last_bar_closed=True)
    assert len(both) >= len(long_only)


def test_rsi2_cooldown_enforces_a_gap_between_entries():
    df = make_ohlcv(n=2000, seed=17, sigma=90.0)
    strat = build_strategy("rsi2_pullback", cooldown_bars=20)
    ts = [s.signal_ts for s in strat.generate(df, last_bar_closed=True)]
    gaps = np.diff(ts)
    assert (gaps >= 20 * 900).all(), "cooldown was not honoured"


def test_bb_fade_trend_filter_reduces_signal_count():
    df = make_ohlcv(n=2000, seed=18, sigma=90.0)
    with_trend = build_strategy("bb_fade", require_trend=True).generate(
        df, last_bar_closed=True)
    without = build_strategy("bb_fade", require_trend=False).generate(
        df, last_bar_closed=True)
    assert len(without) > len(with_trend), "the trend filter is doing nothing"


def test_bb_fade_min_atr_filter_reduces_signal_count():
    df = make_ohlcv(n=2000, seed=19, sigma=90.0)
    loose = build_strategy("bb_fade", min_atr_pct=0.0).generate(df, last_bar_closed=True)
    strict = build_strategy("bb_fade", min_atr_pct=5.0).generate(df, last_bar_closed=True)
    assert len(strict) < len(loose)


def test_donchian_adx_gate_reduces_signal_count():
    df = make_ohlcv(n=2000, seed=20, sigma=90.0)
    loose = build_strategy("donchian_break", min_adx=0.0).generate(df, last_bar_closed=True)
    strict = build_strategy("donchian_break", min_adx=80.0).generate(df, last_bar_closed=True)
    assert len(strict) < len(loose)


# ── Engine integration ────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ALL)
def test_engine_runs_every_strategy_and_fills_after_the_signal(name):
    df = make_ohlcv(n=1500, seed=21, sigma=90.0)
    cfg = BacktestConfig(strategy_name=name, sl_pct=1.0, tp_pct=1.0)
    res = Backtester(cfg).run(CandleFeed(df_to_candles(df)))
    for t in res.trades:
        assert t["signal_ts"] and t["open_ts"] > t["signal_ts"]
        assert t["strategy"].startswith(name)


def test_strategy_name_in_config_is_honoured():
    df = make_ohlcv(n=1200, seed=22, sigma=90.0)
    candles = df_to_candles(df)
    by_cfg = Backtester(BacktestConfig(strategy_name="bb_fade")).run(CandleFeed(candles))
    by_obj = Backtester(BacktestConfig(), strategy=build_strategy("bb_fade")).run(
        CandleFeed(candles))
    assert [t["open_ts"] for t in by_cfg.trades] == [t["open_ts"] for t in by_obj.trades]


def test_max_holding_bars_forces_a_time_exit():
    """Stops and targets placed far out of reach, so only the clock can close."""
    df = make_ohlcv(n=1500, seed=23, sigma=400.0)
    strat = build_strategy("bb_fade", min_atr_pct=0.0)
    cfg = BacktestConfig(sl_pct=50.0, tp_pct=50.0, max_holding_bars=5)
    res = Backtester(cfg, strategy=strat).run(CandleFeed(df_to_candles(df)))
    assert res.trades, "fixture produced no trades; test proves nothing"
    reasons = {t["close_reason"] for t in res.trades}
    assert "TIME" in reasons
    for t in res.trades:
        if t["close_reason"] == "TIME":
            assert t["close_ts"] - t["open_ts"] <= 6 * 900


def test_no_time_exit_when_disabled():
    df = make_ohlcv(n=1500, seed=23, sigma=400.0)
    strat = build_strategy("bb_fade", min_atr_pct=0.0)
    cfg = BacktestConfig(sl_pct=50.0, tp_pct=50.0, max_holding_bars=0)
    res = Backtester(cfg, strategy=strat).run(CandleFeed(df_to_candles(df)))
    assert res.trades
    assert "TIME" not in {t["close_reason"] for t in res.trades}


def test_per_signal_geometry_override_is_used():
    """A strategy may set its own stop/target; the engine must honour it."""
    from backtest.strategy.base import BaseStrategy

    class FixedGeometry(BaseStrategy):
        name = "test_fixed"
        version = "0"

        def generate(self, df, *, last_bar_closed=False):
            ts = epoch_seconds(df.index).to_numpy()
            return [StrategySignal(signal_ts=int(ts[300]), action="BUY",
                                   sl_pct=3.0, tp_pct=9.0)]

    df = make_ohlcv(n=1000, seed=24, sigma=60.0)
    cfg = BacktestConfig(sl_pct=0.25, tp_pct=0.60, fee_pct=0.0, slippage_pct=0.0)
    res = Backtester(cfg, strategy=FixedGeometry()).run(CandleFeed(df_to_candles(df)))
    assert res.trades
    t = res.trades[0]
    assert (t["tp"] - t["entry"]) / (t["entry"] - t["sl"]) == pytest.approx(3.0)
