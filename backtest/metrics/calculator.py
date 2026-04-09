"""
Performance metrics calculator.

Metrics computed:
  - Total PnL (net of fees)
  - Win rate %
  - Profit factor (gross wins / gross losses)
  - Average win / average loss / expectancy
  - Max drawdown % (on equity curve)
  - Sharpe ratio (annualised, risk-free = 0)
  - Calmar ratio (CAGR / max drawdown)
  - Total fees paid
  - Best / worst trade
"""
from __future__ import annotations
import math
from typing import Optional

import numpy as np


def compute_metrics(
    trades:        list,                # list of TradeRecord objects (or dicts)
    initial_cap:   float,
    equity_curve:  list[dict],
) -> dict:
    if not trades:
        return _empty_metrics(initial_cap)

    def _get(t, attr):
        return getattr(t, attr, None) or (t.get(attr) if isinstance(t, dict) else None)

    wins   = [t for t in trades if _get(t, "status") in ("WIN", "WIN")]
    losses = [t for t in trades if _get(t, "status") in ("LOSS", "LOSS")]
    total  = len(trades)

    pnls     = [_get(t, "pnl") or 0.0 for t in trades]
    win_pnls = [_get(t, "pnl") or 0.0 for t in wins]
    los_pnls = [_get(t, "pnl") or 0.0 for t in losses]

    total_pnl    = sum(pnls)
    gross_profit = sum(p for p in win_pnls)
    gross_loss   = abs(sum(p for p in los_pnls))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    win_rate = len(wins) / total * 100 if total else 0.0
    avg_win  = gross_profit / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    expectancy = (win_rate / 100 * avg_win) - ((1 - win_rate / 100) * avg_loss)

    total_fees = sum(
        (_get(t, "entry_fee") or 0.0) + (_get(t, "exit_fee") or 0.0)
        for t in trades
    )

    # Equity curve metrics
    eq_vals = [e["equity"] for e in equity_curve] if equity_curve else [initial_cap]
    max_dd_pct, max_dd_abs = _max_drawdown(eq_vals)

    # Sharpe (daily returns, annualised with sqrt(252))
    sharpe = _sharpe(eq_vals)

    # Calmar: annualised return / max drawdown
    final_eq  = eq_vals[-1] if eq_vals else initial_cap
    n_bars    = len(equity_curve) or 1
    # Assume 15m bars → bars_per_year = 365*24*4 = 35040
    bars_per_year = 35_040
    years  = n_bars / bars_per_year
    cagr   = ((final_eq / initial_cap) ** (1 / years) - 1) * 100 if years > 0 else 0.0
    calmar = cagr / max_dd_pct if max_dd_pct > 0 else float("inf")

    best_trade  = max(pnls) if pnls else 0.0
    worst_trade = min(pnls) if pnls else 0.0

    # Consecutive wins/losses
    max_consec_wins  = _max_consecutive(trades, "WIN",  _get)
    max_consec_loss  = _max_consecutive(trades, "LOSS", _get)

    return {
        "total_trades":     total,
        "wins":             len(wins),
        "losses":           len(losses),
        "win_rate_pct":     round(win_rate, 2),
        "total_pnl":        round(total_pnl, 2),
        "gross_profit":     round(gross_profit, 2),
        "gross_loss":       round(gross_loss, 2),
        "profit_factor":    round(profit_factor, 3),
        "avg_win":          round(avg_win, 2),
        "avg_loss":         round(avg_loss, 2),
        "expectancy":       round(expectancy, 4),
        "total_fees":       round(total_fees, 4),
        "sharpe":           round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_abs": round(max_dd_abs, 2),
        "cagr_pct":         round(cagr, 2),
        "calmar":           round(calmar, 3) if math.isfinite(calmar) else None,
        "best_trade":       round(best_trade, 2),
        "worst_trade":      round(worst_trade, 2),
        "max_consec_wins":  max_consec_wins,
        "max_consec_losses": max_consec_loss,
        "initial_capital":  initial_cap,
        "final_equity":     round(final_eq, 2),
        "return_pct":       round((final_eq - initial_cap) / initial_cap * 100, 2),
    }


def _empty_metrics(initial_cap: float) -> dict:
    return {
        "total_trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
        "total_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
        "profit_factor": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "expectancy": 0.0,
        "total_fees": 0.0, "sharpe": 0.0, "max_drawdown_pct": 0.0, "max_drawdown_abs": 0.0,
        "cagr_pct": 0.0, "calmar": None, "best_trade": 0.0, "worst_trade": 0.0,
        "max_consec_wins": 0, "max_consec_losses": 0,
        "initial_capital": initial_cap, "final_equity": initial_cap, "return_pct": 0.0,
    }


def _max_drawdown(eq: list[float]) -> tuple[float, float]:
    if len(eq) < 2:
        return 0.0, 0.0
    arr    = np.array(eq, dtype=float)
    peak   = np.maximum.accumulate(arr)
    dd     = (arr - peak) / peak * 100
    dd_abs = arr - peak
    return float(-dd.min()), float(-dd_abs.min())


def _sharpe(eq: list[float]) -> float:
    if len(eq) < 2:
        return 0.0
    arr     = np.array(eq, dtype=float)
    returns = np.diff(arr) / arr[:-1]
    if returns.std() == 0:
        return 0.0
    # annualise assuming 15m bars → 4 × 24 × 252 bars per year
    periods_per_year = 4 * 24 * 252
    return float(returns.mean() / returns.std() * math.sqrt(periods_per_year))


def _max_consecutive(trades: list, outcome: str, getter) -> int:
    best = cur = 0
    for t in trades:
        if getter(t, "status") == outcome:
            cur  += 1
            best  = max(best, cur)
        else:
            cur = 0
    return best
