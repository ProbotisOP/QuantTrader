"""
Execution realism: fills, fees, slippage, sizing, the leverage cap, and the
same-bar TP/SL ambiguity policy.

The ambiguity test matters most. Resolving a bar that contains both levels in
the trade's favour is the easiest way to fabricate a profitable backtest, so the
pessimistic choice is pinned here.
"""
from __future__ import annotations

import pytest

from backtest.engine.events import Candle, Direction, TradeStatus
from backtest.engine.position import PositionManager


def _pm(fee=0.0, slip=0.0, equity=10_000.0) -> PositionManager:
    pm = PositionManager(fee_pct=fee, slippage_pct=slip)
    pm.equity = equity
    return pm


def bar(o, h, l, c, ts=1_000) -> Candle:
    return Candle(ts=ts, open=o, high=h, low=l, close=c, volume=1.0)


# ── Sizing ────────────────────────────────────────────────────────────────────

def test_position_size_risks_exactly_the_requested_amount():
    pm = _pm()
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=2.0, tp_pct=4.0, max_notional=1e9)
    assert t is not None
    # stop is 2% away, so risking 100 means 100 / 2.0 = 50 units
    assert t.qty == pytest.approx(50.0)
    assert t.sl == pytest.approx(98.0)
    assert t.tp == pytest.approx(104.0)


def test_leverage_cap_limits_notional():
    """A 0.25% stop at 1% risk implies ~4x notional. The cap must bind."""
    pm = _pm()
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=0.25, tp_pct=0.60, max_notional=10_000.0)
    assert t is not None
    assert t.notional == pytest.approx(10_000.0)
    assert t.qty == pytest.approx(100.0)          # not 400


def test_uncapped_sizing_would_have_been_four_times_equity():
    """Documents the behaviour the cap exists to prevent."""
    pm = _pm()
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=0.25, tp_pct=0.60, max_notional=None)
    assert t.notional == pytest.approx(40_000.0)


def test_refuses_to_open_without_levels_or_with_zero_risk():
    pm = _pm()
    assert pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0) is None
    assert pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=0.0,
                            sl_pct=1.0, tp_pct=2.0) is None


# ── TP/SL levels vs. the realised fill ────────────────────────────────────────

def test_levels_are_anchored_to_the_fill_not_the_requested_price():
    """With slippage the entry moves; R:R must be preserved against the fill."""
    pm = _pm(slip=0.10)                     # 0.10% slippage
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    assert t.entry == pytest.approx(100.10)
    assert t.sl == pytest.approx(100.10 * 0.99)
    assert t.tp == pytest.approx(100.10 * 1.02)
    # risk:reward survives the slippage
    assert (t.tp - t.entry) / (t.entry - t.sl) == pytest.approx(2.0)


def test_sell_levels_are_mirrored():
    pm = _pm(slip=0.10)
    t = pm.open_position(Direction.SELL, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    assert t.entry == pytest.approx(99.90)
    assert t.sl > t.entry and t.tp < t.entry
    assert (t.entry - t.tp) / (t.sl - t.entry) == pytest.approx(2.0)


# ── Bar resolution ────────────────────────────────────────────────────────────

def test_take_profit_hit_closes_as_a_win():
    pm = _pm()
    pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                     sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    closed = pm.on_bar(bar(100, 103, 99.5, 102))
    assert closed is not None
    assert closed.close_reason == "TP"
    assert closed.status == TradeStatus.WIN
    assert closed.close_price == pytest.approx(102.0)


def test_stop_hit_closes_as_a_loss():
    pm = _pm()
    pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                     sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    closed = pm.on_bar(bar(100, 100.5, 98.0, 99))
    assert closed.close_reason == "SL"
    assert closed.status == TradeStatus.LOSS


def test_ambiguous_bar_resolves_against_the_trade():
    """
    A bar whose range spans BOTH the stop and the target is unresolvable at this
    resolution. The stop must win — for longs and shorts alike.
    """
    for direction in (Direction.BUY, Direction.SELL):
        pm = _pm()
        pm.open_position(direction, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
        closed = pm.on_bar(bar(100, 105, 95, 100))       # spans everything
        assert closed is not None
        assert closed.close_reason == "SL", f"{direction} took the favourable fill"
        assert closed.status == TradeStatus.LOSS


def test_no_close_when_the_bar_touches_neither_level():
    pm = _pm()
    pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                     sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    assert pm.on_bar(bar(100, 100.9, 99.2, 100.5)) is None
    assert pm.open_trade is not None


# ── Costs ─────────────────────────────────────────────────────────────────────

def test_fees_are_charged_on_both_legs():
    pm = _pm(fee=0.10)                       # 0.10% per side
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    qty = t.qty
    assert t.entry_fee == pytest.approx(100.0 * qty * 0.001)
    closed = pm.on_bar(bar(100, 103, 99.5, 102))
    assert closed.exit_fee == pytest.approx(102.0 * qty * 0.001)
    gross = (102.0 - 100.0) * qty
    assert closed.pnl == pytest.approx(gross - closed.entry_fee - closed.exit_fee, abs=1e-6)


def test_slippage_worsens_both_legs():
    pm = _pm(slip=0.10)
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    assert t.entry > 100.0                                  # paid up to get in
    closed = pm.force_close(100.0, ts=2, reason="MANUAL")
    assert closed.close_price < 100.0                       # sold down to get out
    assert closed.entry_slippage > 0 and closed.exit_slippage > 0


def test_a_costless_round_trip_at_the_same_price_is_flat():
    pm = _pm()
    pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                     sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    closed = pm.force_close(100.0, ts=2, reason="MANUAL")
    assert closed.pnl == pytest.approx(0.0)


def test_win_loss_is_decided_after_costs_not_before():
    """
    A target hit that nets negative once fees are paid is a LOSS. Labelling it a
    win is how a losing strategy reports a healthy win rate.
    """
    pm = _pm(fee=1.0)                        # deliberately brutal: 1% per side
    pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                     sl_pct=1.0, tp_pct=0.5, max_notional=1e9)
    closed = pm.on_bar(bar(100, 101, 99.6, 100.5))
    assert closed.close_reason == "TP"       # mechanically the target was hit
    assert closed.pnl < 0
    assert closed.status == TradeStatus.LOSS  # but it lost money


def test_short_pnl_sign_is_correct():
    pm = _pm()
    pm.open_position(Direction.SELL, price=100.0, ts=1, risk_usdt=100.0,
                     sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    closed = pm.on_bar(bar(100, 100.5, 97.0, 98.0))
    assert closed.close_reason == "TP"
    assert closed.pnl > 0


def test_equity_accumulates_across_trades():
    pm = _pm(equity=10_000.0)
    for i in range(3):
        pm.open_position(Direction.BUY, price=100.0, ts=i, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
        pm.on_bar(bar(100, 103, 99.5, 102, ts=i))
    assert len(pm.closed_trades) == 3
    assert pm.equity > 10_000.0
    assert pm.closed_trades[-1].equity_at_close == pytest.approx(pm.equity)


def test_unrealized_pnl_is_net_of_the_entry_fee():
    pm = _pm(fee=0.10)
    t = pm.open_position(Direction.BUY, price=100.0, ts=1, risk_usdt=100.0,
                         sl_pct=1.0, tp_pct=2.0, max_notional=1e9)
    raw = (101.0 - t.entry) * t.qty
    assert pm.unrealized_pnl(101.0) == pytest.approx(raw - t.entry_fee, abs=1e-4)
