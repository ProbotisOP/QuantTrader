"""
Performance metrics.

Every figure here is defined so it can be checked by hand against the trade
list and the equity curve. Where a metric is not trustworthy for the sample
size given, it is reported as ``None`` with a reason rather than as a number
that looks authoritative.

Deliberate choices, and why:

* **Sharpe / Sortino are computed on DAILY equity returns**, resampled from the
  bar-level curve, then annualised by ``sqrt(365)``. Computing them on 15m bar
  returns — where equity only moves when a trade closes, so most returns are
  exactly zero — inflates the result by roughly ``sqrt(96)``. The old code did
  that and reported Sharpe values in the tens of thousands.
* **Crypto years are 365 days, not 252.** Spot markets do not close. The old
  code used 252 for Sharpe and 365 for CAGR in the same function.
* **CAGR is suppressed below ``_MIN_CAGR_DAYS`` of history.** Annualising ten
  days of data multiplies it by ~35, which turned a 2% gain into a headline
  CAGR of 24,898,504,292,427%.
* **WIN/LOSS comes from net PnL after costs**, decided in ``PositionManager``.
* **No metric returns inf or NaN.** ``profit_factor`` with zero losses is
  ``None``, not ``inf``, because ``json.dumps`` emits bare ``Infinity`` and
  browser ``JSON.parse`` rejects it.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

# Below this much history, annualised figures are extrapolation, not measurement.
_MIN_CAGR_DAYS = 90.0
_SECONDS_PER_DAY = 86_400.0

_BARS_PER_YEAR: dict[str, int] = {
    "1m": 365 * 24 * 60,
    "3m": 365 * 24 * 20,
    "5m": 365 * 24 * 12,
    "15m": 365 * 24 * 4,
    "30m": 365 * 24 * 2,
    "1h": 365 * 24,
    "2h": 365 * 12,
    "4h": 365 * 6,
    "6h": 365 * 4,
    "12h": 365 * 2,
    "1d": 365,
}


def bars_per_year(timeframe: str) -> int:
    """Bars in a 365-day crypto year. Falls back to 15m if the tf is unknown."""
    return _BARS_PER_YEAR.get(str(timeframe).lower(), _BARS_PER_YEAR["15m"])


def _finite(x: Any) -> Optional[float]:
    """Coerce to a JSON-safe float, or None for NaN/inf/non-numeric."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _round(x: Any, nd: int = 2) -> Optional[float]:
    v = _finite(x)
    return None if v is None else round(v, nd)


def _attr(t: Any, name: str) -> Any:
    """
    Read ``name`` from a TradeRecord or a trade dict.

    The old helper was ``getattr(t, name, None) or t.get(name)``, which returned
    None for any legitimately falsy value — a trade with ``pnl == 0.0`` read as
    missing.
    """
    if isinstance(t, dict):
        return t.get(name)
    return getattr(t, name, None)


def _status(t: Any) -> str:
    s = _attr(t, "status")
    return getattr(s, "value", s) or ""


def buy_and_hold(candles: Sequence[Any], initial_capital: float) -> dict:
    """
    Benchmark: buy the first bar's open, hold to the last bar's close.

    Reported next to the strategy so "profitable" can be judged against the
    alternative of doing nothing. Accepts Candle objects or OHLC dicts.
    """
    if not candles:
        return {}

    def _f(c: Any, *names: str) -> float:
        for nm in names:
            v = c.get(nm) if isinstance(c, dict) else getattr(c, nm, None)
            if v is not None:
                return float(v)
        return float("nan")

    entry = _f(candles[0], "open", "o")
    closes = np.array([_f(c, "close", "c") for c in candles], dtype=float)
    if not math.isfinite(entry) or entry <= 0 or closes.size == 0:
        return {}

    qty = initial_capital / entry
    eq = np.concatenate([[initial_capital], qty * closes])
    peak = np.maximum.accumulate(eq)
    dd = np.where(peak > 0, (eq - peak) / peak * 100.0, 0.0)
    return {
        "entry": _round(entry, 4),
        "exit": _round(closes[-1], 4),
        "return_pct": _round((closes[-1] / entry - 1) * 100),
        "final_equity": _round(eq[-1]),
        "max_drawdown_pct": _round(-dd.min()),
    }


def _daily_returns(equity_curve: Sequence[dict]) -> np.ndarray:
    """
    Collapse a bar-level equity curve to one observation per UTC day, then take
    simple returns. This is the fix for the inflated Sharpe: a 15m curve has ~96
    observations per day, most of them unchanged, and annualising those by
    ``sqrt(35040)`` produces nonsense.
    """
    if len(equity_curve) < 2:
        return np.array([])
    ts = np.array([float(p.get("ts", 0) or 0) for p in equity_curve])
    eq = np.array([float(p.get("equity", 0) or 0) for p in equity_curve])
    if not np.isfinite(ts).all() or ts.max() <= 0:
        return np.array([])

    days = np.floor(ts / _SECONDS_PER_DAY).astype(np.int64)
    # last equity observation of each day, in order
    last_of_day = np.r_[np.flatnonzero(np.diff(days)), len(days) - 1]
    closes = eq[last_of_day]
    if closes.size < 2:
        return np.array([])
    prev = closes[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.where(prev != 0, np.diff(closes) / prev, 0.0)
    return rets[np.isfinite(rets)]


def _sharpe(daily: np.ndarray) -> Optional[float]:
    if daily.size < 2:
        return None
    sd = float(daily.std(ddof=1))
    if sd == 0:
        return None
    return float(daily.mean() / sd * math.sqrt(365.0))


def _sortino(daily: np.ndarray) -> Optional[float]:
    """Downside deviation uses the full sample in the denominator (Sortino's own
    definition), not just the count of negative days."""
    if daily.size < 2:
        return None
    downside = np.minimum(daily, 0.0)
    dd = math.sqrt(float(np.mean(downside ** 2)))
    if dd == 0:
        return None
    return float(daily.mean() / dd * math.sqrt(365.0))


def _drawdowns(eq: np.ndarray) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Returns (max_dd_pct, max_dd_abs, avg_dd_pct) — all positive numbers."""
    if eq.size < 2:
        return 0.0, 0.0, 0.0
    peak = np.maximum.accumulate(eq)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_pct = np.where(peak > 0, (eq - peak) / peak * 100.0, 0.0)
    dd_abs = eq - peak
    in_dd = dd_pct[dd_pct < 0]
    avg_dd = float(-in_dd.mean()) if in_dd.size else 0.0
    return float(-dd_pct.min()), float(-dd_abs.min()), avg_dd


def _max_consecutive(trades: Sequence[Any], outcome: str) -> int:
    best = cur = 0
    for t in trades:
        if _status(t) == outcome:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


# Kept for backwards compatibility with anything importing the old private name.
def _max_drawdown(eq: list[float]) -> tuple[float, float]:
    mx, ab, _ = _drawdowns(np.asarray(eq, dtype=float))
    return (mx or 0.0), (ab or 0.0)


def compute_metrics(
    trades:       Sequence[Any],
    initial_cap:  float,
    equity_curve: Sequence[dict],
    *,
    bars_per_year_: Optional[int] = None,
    bars_per_year:  Optional[int] = None,
    benchmark:      Optional[dict] = None,
    min_trades:     int = 30,
) -> dict:
    """
    Compute the full metric set from closed trades plus the equity curve.

    ``trades`` may be TradeRecord objects or their dicts.

    ``bars_per_year`` is accepted for callers that pass it, but annualisation is
    driven by the equity curve's real time span rather than a bar count, so a
    mislabelled timeframe cannot silently distort Sharpe or CAGR.
    """
    eq = np.array([float(p.get("equity", initial_cap) or 0.0) for p in equity_curve],
                  dtype=float) if equity_curve else np.array([float(initial_cap)])
    ts = [float(p.get("ts", 0) or 0) for p in equity_curve] if equity_curve else []
    span_seconds = (max(ts) - min(ts)) if len(ts) >= 2 else 0.0
    sample_days = span_seconds / _SECONDS_PER_DAY
    n_bars = len(equity_curve) or 1

    if not trades:
        out = _empty_metrics(initial_cap)
        out.update({
            "sample_days": _round(sample_days, 2),
            "bars": n_bars,
            "benchmark": benchmark or {},
            "sample_is_significant": False,
            "notes": ["no trades were taken — nothing to measure"],
        })
        return out

    notes: list[str] = []
    total = len(trades)
    wins = [t for t in trades if _status(t) == "WIN"]
    losses = [t for t in trades if _status(t) == "LOSS"]

    pnls = np.array([_finite(_attr(t, "pnl")) or 0.0 for t in trades], dtype=float)
    win_pnls = np.array([_finite(_attr(t, "pnl")) or 0.0 for t in wins], dtype=float)
    los_pnls = np.array([_finite(_attr(t, "pnl")) or 0.0 for t in losses], dtype=float)

    total_pnl = float(pnls.sum())
    gross_profit = float(win_pnls.sum()) if win_pnls.size else 0.0
    gross_loss = float(abs(los_pnls.sum())) if los_pnls.size else 0.0

    # None, not inf: a strategy with no losing trades has an undefined ratio,
    # and `Infinity` is not valid JSON.
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None
    if profit_factor is None and gross_profit > 0:
        notes.append("profit_factor undefined: no losing trades in this sample")

    win_rate = len(wins) / total * 100.0
    loss_rate = len(losses) / total * 100.0
    avg_win = gross_profit / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else None
    # Expectancy in currency per trade — identical to mean(pnl), stated the long
    # way so it can be reconciled against avg_win/avg_loss by hand.
    expectancy = (win_rate / 100.0 * avg_win) - (loss_rate / 100.0 * avg_loss)

    # Expectancy as % of position notional per trade. Unlike currency
    # expectancy this is independent of position sizing, so configurations with
    # different stop distances (and therefore different sizes under risk-based
    # sizing or a leverage cap) can be compared directly. This is the right
    # objective for judging whether an entry plus its TP/SL geometry has edge.
    pnl_pcts = np.array([_finite(_attr(t, "pnl_pct")) or 0.0 for t in trades], dtype=float)
    expectancy_pct = float(pnl_pcts.mean()) if pnl_pcts.size else 0.0
    # Standard error, so "better" can be distinguished from "noisier".
    expectancy_pct_stderr = (
        float(pnl_pcts.std(ddof=1) / math.sqrt(pnl_pcts.size)) if pnl_pcts.size > 1 else None
    )

    total_fees = float(sum((_finite(_attr(t, "entry_fee")) or 0.0)
                           + (_finite(_attr(t, "exit_fee")) or 0.0) for t in trades))
    total_slippage = float(sum((_finite(_attr(t, "entry_slippage")) or 0.0)
                               + (_finite(_attr(t, "exit_slippage")) or 0.0)
                               for t in trades))
    turnover = float(sum(_finite(_attr(t, "notional")) or 0.0 for t in trades))

    # Exposure: share of the tested span spent holding a position.
    exposure_pct = None
    if span_seconds > 0:
        held = 0.0
        for t in trades:
            o = _finite(_attr(t, "open_ts")) or 0.0
            c = _finite(_attr(t, "close_ts")) or 0.0
            if c > o:
                held += c - o
        exposure_pct = min(held / span_seconds * 100.0, 100.0)

    max_dd_pct, max_dd_abs, avg_dd_pct = _drawdowns(eq)
    final_eq = float(eq[-1]) if eq.size else float(initial_cap)
    return_pct = (final_eq - initial_cap) / initial_cap * 100.0 if initial_cap else 0.0

    daily = _daily_returns(equity_curve)
    sharpe = _sharpe(daily)
    sortino = _sortino(daily)
    if daily.size < 2:
        notes.append("sharpe/sortino undefined: fewer than 2 daily observations")
    elif sharpe is not None and abs(sharpe) > 50:
        # A real equity curve is not this smooth. Values this large mean the
        # daily series is near-deterministic — usually a synthetic curve, a
        # curve that is not marked to market, or too few distinct days.
        notes.append(
            f"sharpe={sharpe:.1f} is implausibly large for a real equity curve; "
            f"check that the curve is marked to market and spans enough days"
        )

    # CAGR / Calmar: only report when the sample is long enough that annualising
    # is interpolation rather than a 35x extrapolation of ten days.
    cagr = None
    calmar = None
    if sample_days >= _MIN_CAGR_DAYS and initial_cap > 0 and final_eq > 0:
        years = sample_days / 365.0
        cagr = ((final_eq / initial_cap) ** (1.0 / years) - 1.0) * 100.0
        if max_dd_pct and max_dd_pct > 0:
            calmar = cagr / max_dd_pct
    elif sample_days > 0:
        notes.append(
            f"cagr/calmar suppressed: {sample_days:.1f} days of data is below the "
            f"{_MIN_CAGR_DAYS:.0f}-day minimum; use return_pct instead"
        )

    recovery = (total_pnl / max_dd_abs) if (max_dd_abs and max_dd_abs > 0) else None

    significant = total >= min_trades
    if not significant:
        notes.append(
            f"sample not significant: {total} trades is below the {min_trades}-trade "
            f"minimum, so win rate and expectancy are dominated by noise"
        )

    by_reason: dict[str, int] = {}
    for t in trades:
        by_reason[_attr(t, "close_reason") or "?"] = \
            by_reason.get(_attr(t, "close_reason") or "?", 0) + 1

    out = {
        "total_trades":      total,
        "wins":              len(wins),
        "losses":            len(losses),
        "win_rate_pct":      _round(win_rate),
        "loss_rate_pct":     _round(loss_rate),
        "total_pnl":         _round(total_pnl),
        "gross_profit":      _round(gross_profit),
        "gross_loss":        _round(gross_loss),
        "profit_factor":     _round(profit_factor, 3),
        "avg_win":           _round(avg_win),
        "avg_loss":          _round(avg_loss),
        "payoff_ratio":      _round(payoff, 3),
        "expectancy":        _round(expectancy, 4),
        "expectancy_pct":    _round(expectancy_pct, 5),
        "expectancy_pct_stderr": _round(expectancy_pct_stderr, 5),
        # t-statistic on per-trade % edge. |t| < 2 means the sample cannot
        # distinguish this from zero edge, however good the headline looks.
        "expectancy_t_stat": _round(
            (expectancy_pct / expectancy_pct_stderr)
            if expectancy_pct_stderr else None, 2),
        "total_fees":        _round(total_fees, 4),
        "total_slippage":    _round(total_slippage, 4),
        "turnover":          _round(turnover),
        "exposure_pct":      _round(exposure_pct),
        "sharpe":            _round(sharpe, 3),
        "sortino":           _round(sortino, 3),
        "max_drawdown_pct":  _round(max_dd_pct),
        "max_drawdown_abs":  _round(max_dd_abs),
        "avg_drawdown_pct":  _round(avg_dd_pct),
        "recovery_factor":   _round(recovery, 3),
        "cagr_pct":          _round(cagr),
        "calmar":            _round(calmar, 3),
        "best_trade":        _round(pnls.max()),
        "worst_trade":       _round(pnls.min()),
        "max_consec_wins":   _max_consecutive(trades, "WIN"),
        "max_consec_losses": _max_consecutive(trades, "LOSS"),
        "initial_capital":   _round(initial_cap),
        "final_equity":      _round(final_eq),
        "return_pct":        _round(return_pct),
        "bars":              n_bars,
        "sample_days":       _round(sample_days, 2),
        "daily_observations": int(daily.size),
        "exits_by_reason":   by_reason,
        "sample_is_significant": significant,
        "benchmark":         benchmark or {},
        "notes":             notes,
    }

    if benchmark:
        bh_ret = _finite(benchmark.get("return_pct"))
        bh_dd = _finite(benchmark.get("max_drawdown_pct"))
        out["excess_return_pct"] = _round((return_pct - bh_ret) if bh_ret is not None else None)
        out["beats_buy_and_hold"] = (
            None if bh_ret is None else bool(return_pct > bh_ret)
        )
        # Return per unit of drawdown, strategy vs. doing nothing.
        out["return_over_maxdd"] = _round(
            (return_pct / max_dd_pct) if max_dd_pct else None, 3)
        out["benchmark_return_over_maxdd"] = _round(
            (bh_ret / bh_dd) if (bh_ret is not None and bh_dd) else None, 3)
    return out


def _empty_metrics(initial_cap: float) -> dict:
    return {
        "total_trades": 0, "wins": 0, "losses": 0,
        "win_rate_pct": 0.0, "loss_rate_pct": 0.0,
        "total_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
        "profit_factor": None, "avg_win": 0.0, "avg_loss": 0.0,
        "payoff_ratio": None, "expectancy": 0.0,
        "expectancy_pct": 0.0, "expectancy_pct_stderr": None,
        "expectancy_t_stat": None,
        "total_fees": 0.0, "total_slippage": 0.0, "turnover": 0.0,
        "exposure_pct": 0.0,
        "sharpe": None, "sortino": None,
        "max_drawdown_pct": 0.0, "max_drawdown_abs": 0.0, "avg_drawdown_pct": 0.0,
        "recovery_factor": None, "cagr_pct": None, "calmar": None,
        "best_trade": 0.0, "worst_trade": 0.0,
        "max_consec_wins": 0, "max_consec_losses": 0,
        "initial_capital": _round(initial_cap), "final_equity": _round(initial_cap),
        "return_pct": 0.0, "bars": 0, "sample_days": 0.0,
        "daily_observations": 0, "exits_by_reason": {},
        "sample_is_significant": False, "benchmark": {}, "notes": [],
    }
