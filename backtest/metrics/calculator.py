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


_BARS_PER_YEAR: dict[str, float] = {
    "1m":  365.25 * 24 * 60,
    "3m":  365.25 * 24 * 20,
    "5m":  365.25 * 24 * 12,
    "15m": 365.25 * 24 * 4,
    "30m": 365.25 * 24 * 2,
    "1h":  365.25 * 24,
    "2h":  365.25 * 12,
    "4h":  365.25 * 6,
    "1d":  365.25,
}
_SECONDS_PER_YEAR = 365.25 * 86_400.0


def _get(t, attr: str):
    if isinstance(t, dict):
        return t.get(attr)
    return getattr(t, attr, None)


def _status_str(t) -> str:
    s = _get(t, "status")
    return s.value if hasattr(s, "value") else str(s or "")


def compute_metrics(
    trades:               list,
    initial_cap:          float,
    equity_curve:         list[dict],
    timeframe:            str = "15m",
    benchmark_return_pct: Optional[float] = None,
    protections_blocked:  int = 0,
) -> dict:
    if not trades:
        return _empty_metrics(initial_cap, benchmark_return_pct, protections_blocked)

    wins   = [t for t in trades if _status_str(t) == "WIN"]
    losses = [t for t in trades if _status_str(t) == "LOSS"]
    total  = len(trades)

    pnls     = [float(_get(t, "pnl") or 0.0) for t in trades]
    win_pnls = [float(_get(t, "pnl") or 0.0) for t in wins]
    los_pnls = [float(_get(t, "pnl") or 0.0) for t in losses]

    total_pnl    = sum(pnls)
    gross_profit = sum(win_pnls)
    gross_loss   = abs(sum(los_pnls))
    profit_factor: Optional[float] = round(gross_profit / gross_loss, 3) if gross_loss > 0 else None

    win_rate   = len(wins) / total * 100.0 if total else 0.0
    avg_win    = gross_profit / len(wins) if wins else 0.0
    avg_loss   = gross_loss / len(losses) if losses else 0.0
    expectancy = (win_rate / 100.0 * avg_win) - ((1.0 - win_rate / 100.0) * avg_loss)

    total_fees = sum(
        float(_get(t, "entry_fee") or 0.0) + float(_get(t, "exit_fee") or 0.0)
        for t in trades
    )

    eq_vals = [float(e["equity"]) for e in equity_curve] if equity_curve else [initial_cap]
    max_dd_pct, max_dd_abs = _max_drawdown(eq_vals)

    sharpe, sortino = _sharpe_sortino(equity_curve, timeframe)

    final_eq = eq_vals[-1] if eq_vals else initial_cap
    ret_pct = round((final_eq - initial_cap) / initial_cap * 100.0, 2) if initial_cap > 0 else 0.0
    bh_rounded = round(benchmark_return_pct, 2) if benchmark_return_pct is not None and math.isfinite(benchmark_return_pct) else None
    alpha_vs_bh = round(ret_pct - bh_rounded, 2) if bh_rounded is not None else None
    elapsed_years = _elapsed_years(equity_curve, timeframe)
    cagr: Optional[float] = None
    if initial_cap > 0 and elapsed_years >= (30.0 / 365.25):
        if final_eq <= 0:
            cagr = -100.0
        else:
            raw_cagr = ((final_eq / initial_cap) ** (1.0 / elapsed_years) - 1.0) * 100.0
            if math.isfinite(raw_cagr):
                cagr = round(raw_cagr, 2)

    calmar: Optional[float] = None
    if cagr is not None and max_dd_pct > 0:
        raw_calmar = cagr / max_dd_pct
        if math.isfinite(raw_calmar):
            calmar = round(raw_calmar, 3)

    best_trade  = max(pnls) if pnls else 0.0
    worst_trade = min(pnls) if pnls else 0.0

    max_consec_wins = _max_consecutive(trades, "WIN")
    max_consec_loss = _max_consecutive(trades, "LOSS")

    return {
        "total_trades":      total,
        "wins":              len(wins),
        "losses":            len(losses),
        "win_rate_pct":      round(win_rate, 2),
        "total_pnl":         round(total_pnl, 2),
        "gross_profit":      round(gross_profit, 2),
        "gross_loss":        round(gross_loss, 2),
        "profit_factor":     profit_factor,
        "avg_win":           round(avg_win, 2),
        "avg_loss":          round(avg_loss, 2),
        "expectancy":        round(expectancy, 4),
        "total_fees":        round(total_fees, 4),
        "sharpe":               round(sharpe, 3),
        "sortino":              round(sortino, 3),
        "max_drawdown_pct":     round(max_dd_pct, 2),
        "max_drawdown_abs":     round(max_dd_abs, 2),
        "cagr_pct":             cagr,
        "calmar":               calmar,
        "best_trade":           round(best_trade, 2),
        "worst_trade":          round(worst_trade, 2),
        "max_consec_wins":      max_consec_wins,
        "max_consec_losses":    max_consec_loss,
        "initial_capital":      initial_cap,
        "final_equity":         round(final_eq, 2),
        "return_pct":           ret_pct,
        "benchmark_return_pct": bh_rounded,
        "alpha_vs_bh_pct":      alpha_vs_bh,
        "protections_blocked":  protections_blocked,
    }


def _empty_metrics(
    initial_cap: float,
    benchmark_return_pct: Optional[float] = None,
    protections_blocked: int = 0,
) -> dict:
    bh_rounded = round(benchmark_return_pct, 2) if benchmark_return_pct is not None and math.isfinite(benchmark_return_pct) else None
    return {
        "total_trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
        "total_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
        "profit_factor": None, "avg_win": 0.0, "avg_loss": 0.0, "expectancy": 0.0,
        "total_fees": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_drawdown_pct": 0.0, "max_drawdown_abs": 0.0,
        "cagr_pct": None, "calmar": None, "best_trade": 0.0, "worst_trade": 0.0,
        "max_consec_wins": 0, "max_consec_losses": 0,
        "initial_capital": initial_cap, "final_equity": initial_cap, "return_pct": 0.0,
        "benchmark_return_pct": bh_rounded,
        "alpha_vs_bh_pct": round(-bh_rounded, 2) if bh_rounded is not None else None,
        "protections_blocked": protections_blocked,
    }


def _elapsed_years(equity_curve: list[dict], timeframe: str) -> float:
    if len(equity_curve) >= 2:
        t0 = equity_curve[0].get("ts")
        t1 = equity_curve[-1].get("ts")
        if t0 is not None and t1 is not None and t1 > t0:
            return (t1 - t0) / _SECONDS_PER_YEAR
    bars_per_year = _BARS_PER_YEAR.get(timeframe, _BARS_PER_YEAR["15m"])
    return len(equity_curve) / bars_per_year if equity_curve else 0.0


def _max_drawdown(eq: list[float]) -> tuple[float, float]:
    if len(eq) < 2:
        return 0.0, 0.0
    arr    = np.array(eq, dtype=float)
    peak   = np.maximum.accumulate(arr)
    dd     = np.where(peak > 0, (arr - peak) / peak * 100.0, 0.0)
    dd_abs = arr - peak
    return float(-dd.min()), float(-dd_abs.min())


def _sharpe_sortino(equity_curve: list[dict], timeframe: str) -> tuple[float, float]:
    """
    Annualised Sharpe & Sortino (365d crypto). Uses daily-resampled equity returns when the
    backtest spans >= 3 UTC days to avoid high-frequency flat-bar distortion.
    """
    if len(equity_curve) < 2:
        return 0.0, 0.0

    daily_map: dict[int, float] = {}
    for pt in equity_curve:
        ts = pt.get("ts")
        if ts is not None:
            daily_map[int(ts // 86400)] = float(pt["equity"])

    if len(daily_map) >= 3:
        vals = np.array([daily_map[d] for d in sorted(daily_map)], dtype=float)
        prev = vals[:-1]
        valid = prev > 0
        if not np.any(valid):
            return 0.0, 0.0
        returns = (vals[1:][valid] - prev[valid]) / prev[valid]
        periods_per_year = 365.0
    else:
        vals = np.array([float(e["equity"]) for e in equity_curve], dtype=float)
        prev = vals[:-1]
        valid = prev > 0
        if not np.any(valid):
            return 0.0, 0.0
        returns = (vals[1:][valid] - prev[valid]) / prev[valid]
        periods_per_year = _BARS_PER_YEAR.get(timeframe, _BARS_PER_YEAR["15m"])

    mean_r = float(returns.mean())
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (mean_r / std * math.sqrt(periods_per_year)) if (std > 0 and math.isfinite(std)) else 0.0
    if not math.isfinite(sharpe):
        sharpe = 0.0

    downside = returns[returns < 0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = (mean_r / down_std * math.sqrt(periods_per_year)) if (down_std > 0 and math.isfinite(down_std)) else sharpe
    if not math.isfinite(sortino):
        sortino = 0.0
    return sharpe, sortino


def _max_consecutive(trades: list, outcome: str) -> int:
    best = cur = 0
    for t in trades:
        if _status_str(t) == outcome:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best
