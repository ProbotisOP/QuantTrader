"""
The no-look-ahead property, tested three independent ways.

This is the single most important property in the repo: a backtest that can see
the future is not a backtest. A 500% return with look-ahead is worth nothing, so
these tests exist to make the claim falsifiable rather than asserted in a
docstring.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agents.volatility_derivative import analyse
from backtest.config import BacktestConfig
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.engine.backtester import Backtester
from tests.conftest import make_ohlcv


def _trade_keys(result) -> list[tuple]:
    return [(t["open_ts"], t["direction"], t["entry"], t["pnl"]) for t in result.trades]


def test_precomputed_and_incremental_agree(long_ohlcv):
    """
    The fast path computes signals once over the whole series; the reference path
    re-runs the strategy on bars[0..i] and structurally cannot see past bar i.
    If they disagree, the fast path is reading the future.
    """
    candles = df_to_candles(long_ohlcv)
    cfg = BacktestConfig()
    fast = Backtester(cfg, signal_mode="precomputed").run(CandleFeed(candles))
    slow = Backtester(cfg, signal_mode="incremental").run(CandleFeed(candles))

    assert len(fast.trades) == len(slow.trades)
    assert _trade_keys(fast) == _trade_keys(slow)
    assert fast.metrics["total_pnl"] == slow.metrics["total_pnl"]


def test_appending_future_bars_cannot_change_past_signals(long_ohlcv):
    """
    Truncating the series must not alter any signal that was already emitted.
    A repainting or forward-looking indicator fails this.
    """
    cut = 900
    full = analyse(long_ohlcv, last_bar_closed=True, include_series=False)
    part = analyse(long_ohlcv.iloc[:cut], last_bar_closed=True, include_series=False)

    last_ts = int(long_ohlcv.index[cut - 1].timestamp())
    full_upto = [s for s in full["signals_history"] if s["signal_ts"] <= last_ts]
    part_upto = [s for s in part["signals_history"] if s["signal_ts"] <= last_ts]

    # The final bar of the truncated frame has no next bar, so its fill price is
    # a placeholder; compare the decision, not that placeholder.
    def decision(s):
        return (s["signal_ts"], s["action"], s["regime"])

    assert [decision(s) for s in full_upto] == [decision(s) for s in part_upto]


def test_entry_price_is_never_the_signal_bar_close(ohlcv):
    """
    A signal generated on a closed bar must fill at the NEXT bar's open. Filling
    at the signal bar's own close is a fill at a price that has already printed.
    """
    res = analyse(ohlcv, last_bar_closed=True, include_series=False)
    ts_to_open = {int(t.timestamp()): float(o) for t, o in
                  zip(ohlcv.index, ohlcv["open"].values)}
    checked = 0
    for s in res["signals_history"]:
        if not s["fill_known"]:
            continue                      # last bar: no next open exists yet
        assert s["ts"] > s["signal_ts"], "entry bar must be after the signal bar"
        assert s["price"] == ts_to_open[s["ts"]], "entry must be the next bar's open"
        checked += 1
    assert checked > 0, "fixture produced no fillable signals; test proves nothing"


def test_backtester_fills_on_the_bar_after_the_signal(long_ohlcv):
    """Every trade's open_ts must be strictly later than its signal_ts."""
    candles = df_to_candles(long_ohlcv)
    res = Backtester(BacktestConfig()).run(CandleFeed(candles))
    assert res.trades, "fixture produced no trades; test proves nothing"
    for t in res.trades:
        if t["signal_ts"]:
            assert t["open_ts"] > t["signal_ts"]
