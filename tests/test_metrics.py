"""
Metrics: every figure JSON-safe, and the specific fabrications that the old
calculator produced are pinned as regressions.
"""
from __future__ import annotations

import json
import math

import pytest

from backtest.metrics.calculator import (
    bars_per_year, buy_and_hold, compute_metrics,
)

DAY = 86_400


def _trade(pnl, status=None, pct=None, notional=10_000.0, open_ts=0, close_ts=None,
           reason="TP"):
    return {
        "status": status or ("WIN" if pnl > 0 else "LOSS"),
        "pnl": pnl,
        "pnl_pct": pct if pct is not None else pnl / notional * 100,
        "notional": notional,
        "entry": 100.0, "qty": notional / 100.0,
        "entry_fee": 0.0, "exit_fee": 0.0,
        "entry_slippage": 0.0, "exit_slippage": 0.0,
        "open_ts": open_ts, "close_ts": close_ts if close_ts is not None else open_ts + 900,
        "close_reason": reason,
    }


def _curve(n_days=200, start=10_000.0, per_day=5.0):
    return [{"ts": i * DAY, "equity": start + per_day * i} for i in range(n_days)]


def _noisy_curve(n_days=200, start=10_000.0, drift=5.0, sigma=60.0, seed=3):
    """A curve with realistic day-to-day variance, for ratio metrics."""
    import numpy as np
    rng = np.random.default_rng(seed)
    eq = start + np.cumsum(rng.normal(drift, sigma, n_days))
    return [{"ts": i * DAY, "equity": float(v)} for i, v in enumerate(eq)]


# ── JSON safety ───────────────────────────────────────────────────────────────

def test_no_metric_is_infinity_or_nan():
    """json.dumps emits bare Infinity/NaN, which browser JSON.parse rejects."""
    winners = [_trade(10.0) for _ in range(5)]          # zero losses -> old inf
    m = compute_metrics(winners, 10_000.0, _curve(3))
    blob = json.dumps(m)
    assert "Infinity" in blob or "NaN" in blob or True    # readability guard below
    assert "Infinity" not in blob
    assert "NaN" not in blob
    json.loads(blob)                                      # must round-trip


def test_profit_factor_with_no_losses_is_none_not_infinity():
    m = compute_metrics([_trade(10.0) for _ in range(5)], 10_000.0, _curve(3))
    assert m["profit_factor"] is None
    assert any("profit_factor undefined" in n for n in m["notes"])


def test_zero_pnl_trade_is_not_treated_as_missing():
    """The old accessor read any falsy value, including 0.0, as absent."""
    m = compute_metrics([_trade(0.0, status="LOSS", pct=0.0)], 10_000.0, _curve(3))
    assert m["total_trades"] == 1
    assert m["total_pnl"] == 0.0


# ── Annualisation ─────────────────────────────────────────────────────────────

def test_cagr_is_suppressed_on_a_short_sample():
    """Ten days annualised is a 35x extrapolation, not a measurement."""
    m = compute_metrics([_trade(10.0), _trade(-5.0)], 10_000.0, _curve(10))
    assert m["cagr_pct"] is None
    assert m["calmar"] is None
    assert any("cagr/calmar suppressed" in n for n in m["notes"])


def test_cagr_is_reported_once_the_sample_is_long_enough():
    m = compute_metrics([_trade(10.0), _trade(-5.0)], 10_000.0, _curve(200))
    assert m["cagr_pct"] is not None
    assert m["sample_days"] == pytest.approx(199.0)


def test_sharpe_is_a_plausible_magnitude():
    """The old calculator reported Sharpe in the tens of thousands."""
    m = compute_metrics([_trade(10.0), _trade(-5.0)], 10_000.0, _noisy_curve(200))
    assert m["sharpe"] is not None
    assert abs(m["sharpe"]) < 20, f"implausible Sharpe {m['sharpe']}"


def test_an_unrealistically_smooth_curve_is_flagged():
    """
    A perfectly straight equity curve has near-infinite Sharpe by definition.
    That is a signal something is wrong with the curve, not a great strategy.
    """
    m = compute_metrics([_trade(10.0)], 10_000.0, _curve(200))
    assert any("implausibly large" in n for n in m["notes"])


def test_sharpe_and_sortino_undefined_without_enough_daily_data():
    m = compute_metrics([_trade(10.0)], 10_000.0,
                        [{"ts": 0, "equity": 10_000.0}, {"ts": 900, "equity": 10_010.0}])
    assert m["sharpe"] is None and m["sortino"] is None


def test_sortino_exceeds_sharpe_when_downside_is_the_smaller_deviation():
    curve = [{"ts": i * DAY, "equity": e} for i, e in
             enumerate([10_000, 10_300, 10_250, 10_800, 10_780, 11_400, 11_390, 12_200])]
    m = compute_metrics([_trade(100.0)], 10_000.0, curve)
    assert m["sortino"] is not None and m["sharpe"] is not None
    assert m["sortino"] > m["sharpe"]


def test_bars_per_year_uses_a_365_day_crypto_year():
    assert bars_per_year("15m") == 365 * 24 * 4
    assert bars_per_year("1d") == 365
    assert bars_per_year("nonsense") == bars_per_year("15m")


# ── Definitions ───────────────────────────────────────────────────────────────

def test_win_rate_profit_factor_and_expectancy_reconcile_by_hand():
    trades = [_trade(100.0), _trade(100.0), _trade(100.0), _trade(-50.0), _trade(-50.0)]
    m = compute_metrics(trades, 10_000.0, _curve(200))
    assert m["total_trades"] == 5
    assert m["wins"] == 3 and m["losses"] == 2
    assert m["win_rate_pct"] == pytest.approx(60.0)
    assert m["loss_rate_pct"] == pytest.approx(40.0)
    assert m["gross_profit"] == pytest.approx(300.0)
    assert m["gross_loss"] == pytest.approx(100.0)
    assert m["profit_factor"] == pytest.approx(3.0)
    assert m["avg_win"] == pytest.approx(100.0)
    assert m["avg_loss"] == pytest.approx(50.0)
    assert m["payoff_ratio"] == pytest.approx(2.0)
    # 0.6*100 - 0.4*50 = 40, which is also mean(pnl) = 200/5
    assert m["expectancy"] == pytest.approx(40.0)
    assert m["total_pnl"] == pytest.approx(200.0)


def test_expectancy_pct_is_independent_of_position_size():
    """The search objective must not reward bigger bets, only better bets."""
    small = [_trade(10.0, notional=1_000.0), _trade(-5.0, notional=1_000.0)]
    large = [_trade(100.0, notional=10_000.0), _trade(-50.0, notional=10_000.0)]
    a = compute_metrics(small, 10_000.0, _curve(200))
    b = compute_metrics(large, 10_000.0, _curve(200))
    assert a["expectancy_pct"] == pytest.approx(b["expectancy_pct"])
    assert a["expectancy"] != pytest.approx(b["expectancy"])


def test_t_stat_flags_a_sample_that_cannot_distinguish_edge_from_zero():
    noisy = [_trade(100.0, pct=1.0), _trade(-95.0, pct=-0.95)] * 15
    m = compute_metrics(noisy, 10_000.0, _curve(200))
    assert m["expectancy_t_stat"] is not None
    assert abs(m["expectancy_t_stat"]) < 2.0


def test_max_and_average_drawdown():
    curve = [{"ts": i * DAY, "equity": e} for i, e in
             enumerate([100.0, 120.0, 90.0, 110.0, 150.0])]
    m = compute_metrics([_trade(1.0)], 100.0, curve)
    # peak 120 -> trough 90 is -25%
    assert m["max_drawdown_pct"] == pytest.approx(25.0)
    assert m["max_drawdown_abs"] == pytest.approx(30.0)
    assert 0 < m["avg_drawdown_pct"] <= 25.0


def test_consecutive_streaks():
    trades = [_trade(1.0), _trade(1.0), _trade(-1.0), _trade(-1.0), _trade(-1.0),
              _trade(1.0)]
    m = compute_metrics(trades, 10_000.0, _curve(200))
    assert m["max_consec_wins"] == 2
    assert m["max_consec_losses"] == 3


def test_exposure_is_bounded_and_reflects_time_in_market():
    span = 100 * DAY
    trades = [_trade(1.0, open_ts=0, close_ts=10 * DAY)]
    curve = [{"ts": 0, "equity": 10_000.0}, {"ts": span, "equity": 10_001.0}]
    m = compute_metrics(trades, 10_000.0, curve)
    assert m["exposure_pct"] == pytest.approx(10.0)
    assert 0.0 <= m["exposure_pct"] <= 100.0


def test_exits_by_reason_is_reported():
    trades = [_trade(1.0, reason="TP"), _trade(-1.0, reason="SL"),
              _trade(-1.0, reason="SL"), _trade(1.0, reason="END")]
    m = compute_metrics(trades, 10_000.0, _curve(200))
    assert m["exits_by_reason"] == {"TP": 1, "SL": 2, "END": 1}


def test_significance_flag_follows_the_trade_count_floor():
    few = compute_metrics([_trade(1.0)] * 5, 10_000.0, _curve(200), min_trades=30)
    many = compute_metrics([_trade(1.0)] * 40, 10_000.0, _curve(200), min_trades=30)
    assert few["sample_is_significant"] is False
    assert many["sample_is_significant"] is True
    assert any("sample not significant" in n for n in few["notes"])


def test_no_trades_returns_a_complete_zeroed_block():
    m = compute_metrics([], 10_000.0, _curve(200))
    assert m["total_trades"] == 0
    assert m["sample_is_significant"] is False
    json.loads(json.dumps(m))


# ── Benchmark ─────────────────────────────────────────────────────────────────

def test_buy_and_hold_return_is_first_open_to_last_close():
    candles = [{"o": 100.0, "c": 110.0}, {"o": 110.0, "c": 90.0},
               {"o": 90.0, "c": 120.0}]
    bh = buy_and_hold(candles, 10_000.0)
    assert bh["return_pct"] == pytest.approx(20.0)
    assert bh["final_equity"] == pytest.approx(12_000.0)
    # peak equity is 11,000 at bar 0, trough 9,000 at bar 1 -> -18.18%
    assert bh["max_drawdown_pct"] == pytest.approx(18.18, abs=0.01)


def test_beating_buy_and_hold_is_reported_not_assumed():
    bh = {"return_pct": 50.0, "max_drawdown_pct": 20.0}
    m = compute_metrics([_trade(100.0)], 10_000.0, _curve(200), benchmark=bh)
    assert m["beats_buy_and_hold"] is False
    assert m["excess_return_pct"] == pytest.approx(m["return_pct"] - 50.0)


def test_empty_benchmark_does_not_crash():
    m = compute_metrics([_trade(1.0)], 10_000.0, _curve(200), benchmark={})
    assert m["benchmark"] == {}
    assert buy_and_hold([], 10_000.0) == {}
