"""
Paper trading engine: signal handling, cost accounting, and the live-loop bugs
that made the running system's statistics meaningless.
"""
from __future__ import annotations

import pandas as pd
import pytest

from agents.paper_trader import PaperTrader

BAR = 900
T0 = 1_800_000_000


def _pt(**kw) -> PaperTrader:
    kw.setdefault("fee_pct", 0.0)
    kw.setdefault("slippage_pct", 0.0)
    kw.setdefault("journal", False)
    return PaperTrader(**kw)


# ── De-duplication watermark ──────────────────────────────────────────────────

def test_signals_are_deduplicated_by_bar_not_wall_clock():
    """
    Regression: the live loop stamped signals with time.time(). Candle stamps are
    always in the past, so the wall-clock watermark blocked every real signal
    from then on.
    """
    pt = _pt()
    wall_clock_now = T0 + 500_000
    pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=wall_clock_now, signal_ts=T0)
    pt.on_price(101.5, wall_clock_now + 1)          # close it, trader is flat
    assert pt.open_trade is None

    # A later candle must still be accepted even though its stamp < wall clock.
    opened = pt.on_signal("SELL", 100.0, 99.0, 101.0,
                          ts=wall_clock_now + 10, signal_ts=T0 + BAR)
    assert opened is not None, "a genuine later-bar signal was discarded"
    assert pt.open_trade is not None


def test_the_same_bar_cannot_open_two_trades():
    pt = _pt()
    assert pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0, signal_ts=T0) is not None
    pt.on_price(101.5, T0 + 1)
    assert pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0 + 5, signal_ts=T0) is None


def test_no_reentry_churn_while_a_regime_persists():
    """
    Regression: the removed gap-fill branch opened a trade on every 10s tick for
    as long as current_signal stayed non-HOLD. Six ticks produced six trades.
    """
    pt = _pt()
    for tick in range(6):
        ts = T0 + tick * 10
        pt.on_signal("BUY", 100.0, 100.5, 99.5, ts=ts, signal_ts=T0)
        pt.on_price(100.6, ts + 1)
    assert pt._stats["total"] == 1, "one signal bar must produce one trade"


def test_same_direction_signal_does_not_stack():
    pt = _pt()
    pt.on_signal("BUY", 100.0, 105.0, 95.0, ts=T0, signal_ts=T0)
    first = pt.open_trade
    assert pt.on_signal("BUY", 101.0, 106.0, 96.0, ts=T0 + 5, signal_ts=T0 + BAR) is None
    assert pt.open_trade is first


def test_opposite_signal_reverses_and_records_the_reason():
    pt = _pt()
    pt.on_signal("BUY", 100.0, 105.0, 95.0, ts=T0, signal_ts=T0)
    pt.on_signal("SELL", 102.0, 97.0, 107.0, ts=T0 + 5, signal_ts=T0 + BAR)
    assert pt.closed_trades[-1].close_reason == "REVERSE"
    assert pt.open_trade.direction == "SELL"


@pytest.mark.parametrize("bad", ["HOLD", "", "buy", None])
def test_non_actionable_signals_are_ignored(bad):
    pt = _pt()
    assert pt.on_signal(bad, 100.0, 101.0, 99.0, ts=T0, signal_ts=T0) is None
    assert pt.open_trade is None


# ── Exits ─────────────────────────────────────────────────────────────────────

def test_take_profit_and_stop_are_labelled_and_signed_correctly():
    for direction, tp, sl, tp_tick, sl_tick in (
        ("BUY", 101.0, 99.0, 101.2, 98.8),
        ("SELL", 99.0, 101.0, 98.8, 101.2),
    ):
        pt = _pt()
        pt.on_signal(direction, 100.0, tp, sl, ts=T0, signal_ts=T0)
        closed = pt.on_price(tp_tick, T0 + 1)
        assert closed.close_reason == "TP" and closed.status == "WIN"
        assert closed.pnl > 0

        pt = _pt()
        pt.on_signal(direction, 100.0, tp, sl, ts=T0, signal_ts=T0)
        closed = pt.on_price(sl_tick, T0 + 1)
        assert closed.close_reason == "SL" and closed.status == "LOSS"
        assert closed.pnl < 0


def test_a_gapped_tick_fills_at_the_tick_not_at_the_level():
    """The old engine always filled at exactly t.sl however far price had gapped."""
    pt = _pt()
    pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0, signal_ts=T0)
    closed = pt.on_price(90.0, T0 + 1)          # gapped straight through the stop
    assert closed.close_price == pytest.approx(90.0)
    assert closed.close_price < 99.0


def test_manual_close_is_recorded_as_manual():
    pt = _pt()
    pt.on_signal("BUY", 100.0, 105.0, 95.0, ts=T0, signal_ts=T0)
    d = pt.close_now(102.0, T0 + 10)
    assert d["close_reason"] == "MANUAL" and d["status"] == "WIN"
    assert pt.close_now(102.0, T0 + 20) is None      # nothing left to close


def test_price_ticks_are_ignored_when_flat():
    pt = _pt()
    assert pt.on_price(12345.0, T0) is None


# ── Costs ─────────────────────────────────────────────────────────────────────

def test_fees_and_slippage_are_charged_on_both_legs():
    pt = _pt(fee_pct=0.04, slippage_pct=0.02)
    t = pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0, signal_ts=T0)
    assert t.entry > 100.0                       # paid slippage to get in
    assert t.entry_fee > 0 and t.entry_slippage > 0
    closed = pt.on_price(101.0, T0 + 1)
    assert closed.exit_fee > 0 and closed.exit_slippage > 0
    assert closed.close_price < 101.0            # paid slippage to get out


def test_a_costed_target_hit_can_still_be_a_net_loss():
    """Labelling that a WIN is how a losing system reports a good win rate."""
    pt = _pt(fee_pct=1.0, slippage_pct=0.0)
    pt.on_signal("BUY", 100.0, 100.5, 99.0, ts=T0, signal_ts=T0)
    closed = pt.on_price(100.5, T0 + 1)
    assert closed.close_reason == "TP"
    assert closed.pnl < 0
    assert closed.status == "LOSS"


def test_costless_round_trip_at_entry_is_flat():
    pt = _pt()
    pt.on_signal("BUY", 100.0, 110.0, 90.0, ts=T0, signal_ts=T0)
    closed = pt.close_now(100.0, T0 + 5)
    assert closed["pnl"] == pytest.approx(0.0)


# ── Sizing ────────────────────────────────────────────────────────────────────

def test_leverage_cap_binds_on_tight_stops():
    pt = _pt(initial_capital=10_000.0, risk_per_trade_pct=1.0, max_leverage=1.0)
    t = pt.on_signal("BUY", 100.0, 100.6, 99.75, ts=T0, signal_ts=T0)
    assert t.entry * t.qty == pytest.approx(10_000.0)     # not 4x that


def test_zero_stop_distance_is_refused():
    pt = _pt()
    assert pt.on_signal("BUY", 100.0, 101.0, 100.0, ts=T0, signal_ts=T0) is None


# ── Level anchoring ───────────────────────────────────────────────────────────

def test_percentage_levels_are_anchored_to_the_realised_fill():
    """
    Regression from a live 4h trade. The trading loop computed TP/SL from the
    pre-slippage signal price while the entry was the post-slippage fill, so the
    true R:R drifted: 0.740 against an intended 2.87/3.83 = 0.749.
    """
    pt = _pt(slippage_pct=0.02)
    t = pt.on_signal("BUY", 77_752.00, ts=T0, signal_ts=T0,
                     tp_pct=2.87, sl_pct=3.83)
    assert t is not None
    assert t.entry == pytest.approx(77_767.55, abs=0.01)   # fill, with slippage
    assert (t.tp - t.entry) / t.entry * 100 == pytest.approx(2.87, abs=0.001)
    assert (t.entry - t.sl) / t.entry * 100 == pytest.approx(3.83, abs=0.001)
    assert (t.tp - t.entry) / (t.entry - t.sl) == pytest.approx(2.87 / 3.83, rel=1e-4)


def test_sell_percentage_levels_are_mirrored_around_the_fill():
    pt = _pt(slippage_pct=0.02)
    t = pt.on_signal("SELL", 77_752.00, ts=T0, signal_ts=T0,
                     tp_pct=2.87, sl_pct=3.83)
    assert t.entry < 77_752.00                              # sold down to get in
    assert (t.entry - t.tp) / t.entry * 100 == pytest.approx(2.87, abs=0.001)
    assert (t.sl - t.entry) / t.entry * 100 == pytest.approx(3.83, abs=0.001)


def test_risk_reward_is_identical_with_and_without_slippage():
    """The whole point: cost assumptions must not move the configured R:R."""
    a = _pt(slippage_pct=0.0).on_signal("BUY", 100.0, ts=T0, signal_ts=T0,
                                        tp_pct=2.87, sl_pct=3.83)
    b = _pt(slippage_pct=0.5).on_signal("BUY", 100.0, ts=T0, signal_ts=T0,
                                        tp_pct=2.87, sl_pct=3.83)
    rr_a = (a.tp - a.entry) / (a.entry - a.sl)
    rr_b = (b.tp - b.entry) / (b.entry - b.sl)
    assert rr_a == pytest.approx(rr_b, rel=1e-3)


def test_paper_and_backtest_agree_on_levels_for_the_same_fill():
    """Paper and backtest must be measuring the same trade."""
    from backtest.engine.events import Direction
    from backtest.engine.position import PositionManager

    pm = PositionManager(fee_pct=0.04, slippage_pct=0.02)
    pm.equity = 10_000.0
    bt = pm.open_position(Direction.BUY, price=77_752.00, ts=T0, risk_usdt=100.0,
                          tp_pct=2.87, sl_pct=3.83, max_notional=10_000.0)

    pt = _pt(fee_pct=0.04, slippage_pct=0.02, initial_capital=10_000.0)
    pp = pt.on_signal("BUY", 77_752.00, ts=T0, signal_ts=T0,
                      tp_pct=2.87, sl_pct=3.83)

    assert pp.entry == pytest.approx(bt.entry, abs=0.01)
    assert pp.tp == pytest.approx(bt.tp, abs=0.01)
    assert pp.sl == pytest.approx(bt.sl, abs=0.01)
    assert pp.qty == pytest.approx(bt.qty, rel=1e-6)


def test_absolute_levels_are_still_honoured_for_explicit_callers():
    pt = _pt()
    t = pt.on_signal("BUY", 100.0, 110.0, 90.0, ts=T0, signal_ts=T0)
    assert t.tp == pytest.approx(110.0) and t.sl == pytest.approx(90.0)


def test_percentages_take_precedence_over_absolute_levels():
    pt = _pt()
    t = pt.on_signal("BUY", 100.0, 999.0, 1.0, ts=T0, signal_ts=T0,
                     tp_pct=2.0, sl_pct=1.0)
    assert t.tp == pytest.approx(102.0) and t.sl == pytest.approx(99.0)


def test_no_levels_at_all_is_refused():
    pt = _pt()
    assert pt.on_signal("BUY", 100.0, ts=T0, signal_ts=T0) is None


def test_replay_accepts_percentage_rows():
    idx = pd.date_range("2026-01-01", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": 100.0, "high": [100.0, 100.0, 103.0, 100.0],
                       "low": 99.5, "close": 100.0, "volume": 1.0}, index=idx)
    pt = _pt()
    pt.replay([{"ts": int(idx[1].timestamp()), "signal_ts": int(idx[0].timestamp()),
                "action": "BUY", "price": 100.0,
                "tp_pct": 2.0, "sl_pct": 1.0, "regime": "x"}], df)
    assert pt._stats["total"] == 1
    assert pt.closed_trades[0].close_reason == "TP"


# ── Statistics ────────────────────────────────────────────────────────────────

def test_statistics_survive_history_trimming():
    """
    Regression: stats were recomputed from a fixed-size list, so once it filled
    the reported totals silently began excluding older trades.
    """
    pt = _pt(max_history=5)
    for i in range(20):
        ts = T0 + i * BAR
        pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=ts, signal_ts=ts)
        pt.on_price(101.0, ts + 1)
    stats = pt.get_status()["stats"]
    assert stats["total"] == 20
    assert stats["wins"] == 20
    assert len(pt.closed_trades) == 5
    assert stats["history_capped"] is True


def test_status_reports_costs_equity_and_exit_reasons():
    pt = _pt(fee_pct=0.04, slippage_pct=0.02)
    pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0, signal_ts=T0)
    pt.on_price(101.0, T0 + 1)
    s = pt.get_status()["stats"]
    for key in ("total_fees", "total_slippage", "equity", "return_pct",
                "exits_by_reason"):
        assert key in s
    assert s["exits_by_reason"] == {"TP": 1}


def test_unrealized_pnl_is_net_of_the_entry_fee():
    pt = _pt(fee_pct=0.04)
    t = pt.on_signal("BUY", 100.0, 110.0, 90.0, ts=T0, signal_ts=T0)
    st = pt.get_status(current_price=101.0)
    expected = (101.0 - t.entry) * t.qty - t.entry_fee
    assert st["open_trade"]["unrealized_pnl"] == pytest.approx(round(expected, 2))


def test_reset_clears_everything_including_the_watermark():
    pt = _pt()
    pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0, signal_ts=T0)
    pt.on_price(101.0, T0 + 1)
    pt.reset()
    assert pt._stats["total"] == 0 and pt._last_sig_ts == 0
    assert pt.equity == pt.initial_capital
    # a previously-seen bar is actionable again after a reset
    assert pt.on_signal("BUY", 100.0, 101.0, 99.0, ts=T0, signal_ts=T0) is not None


# ── Replay ────────────────────────────────────────────────────────────────────

def test_replay_resolves_an_ambiguous_bar_as_a_stop():
    """Same pessimistic policy as the backtester, for the same reason."""
    idx = pd.date_range("2026-01-01", periods=3, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": [100.0, 100.0, 100.0], "high": [100.0, 110.0, 100.0],
                       "low": [100.0, 90.0, 100.0], "close": [100.0, 100.0, 100.0],
                       "volume": 1.0}, index=idx)
    entry_ts = int(idx[1].timestamp())
    pt = _pt()
    pt.replay([{"ts": entry_ts, "signal_ts": int(idx[0].timestamp()), "action": "BUY",
                "price": 100.0, "tp": 105.0, "sl": 95.0, "regime": "expansion"}], df)
    assert len(pt.closed_trades) == 1
    assert pt.closed_trades[0].close_reason == "SL"


def test_replay_on_empty_input_is_a_noop():
    pt = _pt()
    pt.replay([], pd.DataFrame())
    assert pt._stats["total"] == 0 and pt.open_trade is None
