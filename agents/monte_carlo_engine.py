"""
Monte Carlo Analysis Engine — Volatility Derivative v2
═══════════════════════════════════════════════════════

Three simulation methods:

  1. Bootstrap Reshuffling
     Random draw-with-replacement from historical trade returns.
     Reveals path-dependence risk: what drawdowns are probable
     when the same trades happen in a different order?

  2. Regime-Switching Monte Carlo
     Builds a Markov transition matrix from the tagged regime of
     each trade (Expansion / Neutral / Compression). Simulated
     paths respect the natural clustering of crypto volatility
     spikes — consecutive expansion trades are more likely than
     random sampling would imply.

  3. Parametric Fat-Tail Slippage
     In live crypto, flash crashes can blow past a -0.25% SL.
     Models SL slippage as a heavy-tailed Pareto distribution.
     Shows whether the strategy's 1:2.4 R:R survives extreme
     execution conditions.

Input:  list of closed trade dicts (from paper_trader or backtester)
Output: MonteCarloResult dataclass (fully JSON-serialisable)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ─── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class MonteCarloResult:
    n_sims:  int
    n_trades: int
    initial_capital: float

    # ── Bootstrap (method 1) ──────────────────────────────────────────────────
    # Percentile equity curves  [P5, P25, P50, P75, P95]  shape (5, n_trades+1)
    bootstrap_curves_pct: list[list[float]] = field(default_factory=list)
    # Distribution of final equity
    bootstrap_final_hist: dict = field(default_factory=dict)   # {bins, counts}
    # Distribution of max drawdown %
    bootstrap_dd_hist:    dict = field(default_factory=dict)
    # Consecutive-loss distribution  {streak_len: probability}
    consec_loss_dist:     dict = field(default_factory=dict)

    # Key statistics
    ev_mean:   float = 0.0   # mean PnL per trade (USDT)
    ev_ci_low: float = 0.0   # 5th  percentile EV
    ev_ci_high:float = 0.0   # 95th percentile EV
    ev_positive_prob: float = 0.0   # P(final equity > initial)

    dd_p50: float = 0.0
    dd_p95: float = 0.0
    dd_p99: float = 0.0

    consec_loss_p50: int = 0
    consec_loss_p95: int = 0

    # ── Regime switching (method 2) ───────────────────────────────────────────
    transition_matrix: dict = field(default_factory=dict)   # {from: {to: prob}}
    regime_counts:     dict = field(default_factory=dict)   # {regime: count}
    regime_curves_pct: list[list[float]] = field(default_factory=list)
    regime_ev_mean:    float = 0.0
    regime_ev_ci_low:  float = 0.0
    regime_ev_ci_high: float = 0.0
    regime_dd_p95:     float = 0.0

    # ── Parametric fat-tail (method 3) ────────────────────────────────────────
    fat_tail_curves_pct: list[list[float]] = field(default_factory=list)
    fat_tail_ev_mean:    float = 0.0
    fat_tail_dd_p95:     float = 0.0
    fat_tail_ruin_prob:  float = 0.0   # P(equity drops > 30%)
    # Slippage params fitted
    slippage_scale: float = 0.0
    slippage_alpha: float = 0.0

    def to_dict(self) -> dict:
        return {
            "n_sims":           self.n_sims,
            "n_trades":         self.n_trades,
            "initial_capital":  self.initial_capital,
            "bootstrap": {
                "curves_pct":      self.bootstrap_curves_pct,
                "final_hist":      self.bootstrap_final_hist,
                "dd_hist":         self.bootstrap_dd_hist,
                "consec_loss_dist":self.consec_loss_dist,
                "ev_mean":         round(self.ev_mean, 4),
                "ev_ci_low":       round(self.ev_ci_low, 4),
                "ev_ci_high":      round(self.ev_ci_high, 4),
                "ev_positive_prob":round(self.ev_positive_prob, 4),
                "dd_p50":          round(self.dd_p50, 3),
                "dd_p95":          round(self.dd_p95, 3),
                "dd_p99":          round(self.dd_p99, 3),
                "consec_loss_p50": self.consec_loss_p50,
                "consec_loss_p95": self.consec_loss_p95,
            },
            "regime": {
                "transition_matrix": self.transition_matrix,
                "regime_counts":     self.regime_counts,
                "curves_pct":        self.regime_curves_pct,
                "ev_mean":           round(self.regime_ev_mean, 4),
                "ev_ci_low":         round(self.regime_ev_ci_low, 4),
                "ev_ci_high":        round(self.regime_ev_ci_high, 4),
                "dd_p95":            round(self.regime_dd_p95, 3),
            },
            "fat_tail": {
                "curves_pct":    self.fat_tail_curves_pct,
                "ev_mean":       round(self.fat_tail_ev_mean, 4),
                "dd_p95":        round(self.fat_tail_dd_p95, 3),
                "ruin_prob":     round(self.fat_tail_ruin_prob, 4),
                "slippage_scale":round(self.slippage_scale, 6),
                "slippage_alpha":round(self.slippage_alpha, 3),
            },
        }


# ─── Public API ───────────────────────────────────────────────────────────────

def run(
    trades:          list[dict],
    initial_capital: float = 10_000.0,
    n_sims:          int   = 10_000,
    tp_pct:          float = 0.60,
    sl_pct:          float = 0.25,
    ruin_threshold:  float = 0.30,   # drawdown % considered "ruin"
    fat_tail_alpha:  float = 2.5,    # Pareto shape for slippage (lower = fatter tail)
    fat_tail_scale:  float = 0.05,   # Pareto scale (% of SL size) — typical = 5% of 0.25%
    seed:            int   = 42,
) -> MonteCarloResult:
    """
    Run all three Monte Carlo methods and return a MonteCarloResult.

    trades: list of dicts with keys: pnl, pnl_pct, status, direction,
            entry, tp, sl, open_ts, close_ts, close_reason, regime (optional)
    """
    rng = np.random.default_rng(seed)

    if len(trades) < 5:
        return _empty_result(n_sims, len(trades), initial_capital)

    # ── Extract returns ───────────────────────────────────────────────────────
    returns    = np.array([t.get("pnl") or 0.0 for t in trades], dtype=float)
    pnl_pcts   = np.array([t.get("pnl_pct") or 0.0 for t in trades], dtype=float)
    statuses   = [t.get("status", "") for t in trades]
    regimes    = [t.get("regime", "expansion") or "expansion" for t in trades]
    n_trades   = len(returns)

    result = MonteCarloResult(
        n_sims          = n_sims,
        n_trades        = n_trades,
        initial_capital = initial_capital,
    )

    # ── Method 1: Bootstrap reshuffling ───────────────────────────────────────
    _run_bootstrap(result, returns, initial_capital, n_sims, ruin_threshold, rng)

    # ── Method 2: Regime-switching ────────────────────────────────────────────
    _run_regime_switching(result, returns, regimes, initial_capital, n_sims, ruin_threshold, rng)

    # ── Method 3: Parametric fat-tail slippage ────────────────────────────────
    _run_fat_tail(result, trades, returns, statuses, initial_capital, n_sims,
                  sl_pct, ruin_threshold, fat_tail_alpha, fat_tail_scale, rng)

    return result


# ─── Method 1: Bootstrap ──────────────────────────────────────────────────────

def _run_bootstrap(
    result: MonteCarloResult,
    returns: np.ndarray,
    initial_capital: float,
    n_sims: int,
    ruin_threshold: float,
    rng: np.random.Generator,
) -> None:
    n = len(returns)
    # Draw n_sims × n_trades with replacement
    idx   = rng.integers(0, n, size=(n_sims, n))
    draws = returns[idx]   # shape (n_sims, n)

    # Equity curves: cumsum of returns + initial capital
    cum   = np.cumsum(draws, axis=1)                         # (n_sims, n)
    equity= np.hstack([np.full((n_sims, 1), initial_capital),
                       initial_capital + cum])               # (n_sims, n+1)

    # Final equities
    finals = equity[:, -1]

    # Max drawdown per simulation
    peak   = np.maximum.accumulate(equity, axis=1)
    dd_abs = equity - peak
    dd_pct = np.where(peak > 0, dd_abs / peak * 100, 0.0)
    max_dd = -dd_pct.min(axis=1)   # positive percentage

    # Percentile curves (P5, P25, P50, P75, P95)
    pcts = np.percentile(equity, [5, 25, 50, 75, 95], axis=0)
    result.bootstrap_curves_pct = [
        [round(float(v), 2) for v in row] for row in pcts
    ]

    # EV statistics
    ev_per_trade = (finals - initial_capital) / n
    result.ev_mean       = float(np.mean(ev_per_trade))
    result.ev_ci_low     = float(np.percentile(ev_per_trade, 5))
    result.ev_ci_high    = float(np.percentile(ev_per_trade, 95))
    result.ev_positive_prob = float(np.mean(finals > initial_capital))

    # Drawdown stats
    result.dd_p50 = float(np.percentile(max_dd, 50))
    result.dd_p95 = float(np.percentile(max_dd, 95))
    result.dd_p99 = float(np.percentile(max_dd, 99))

    # Final equity histogram
    f_min, f_max = float(finals.min()), float(finals.max())
    if f_max <= f_min:
        f_max = f_min + 1.0
    bins = np.linspace(f_min, f_max, 40)
    counts, edges = np.histogram(finals, bins=bins)
    result.bootstrap_final_hist = {
        "bins":   [round(float(e), 2) for e in edges],
        "counts": [int(c) for c in counts],
    }

    # Drawdown histogram
    dd_max = float(max_dd.max())
    dd_bins = np.linspace(0.0, dd_max if dd_max > 0 else 1.0, 40)
    dd_counts, dd_edges = np.histogram(max_dd, bins=dd_bins)
    result.bootstrap_dd_hist = {
        "bins":   [round(float(e), 3) for e in dd_edges],
        "counts": [int(c) for c in dd_counts],
    }

    # Consecutive loss distribution
    consec = _sim_consec_losses(draws < 0)
    freq   = {}
    for s in consec:
        freq[s] = freq.get(s, 0) + 1
    total = len(consec)
    result.consec_loss_dist = {
        str(k): round(v / total, 4)
        for k, v in sorted(freq.items())
    }
    result.consec_loss_p50 = int(np.percentile(consec, 50))
    result.consec_loss_p95 = int(np.percentile(consec, 95))


# ─── Method 2: Regime-switching ───────────────────────────────────────────────

_REGIMES = ["expansion", "neutral", "compression"]

def _build_transition_matrix(regimes: list[str]) -> dict[str, dict[str, float]]:
    """P(to | from) estimated from historical regime sequence."""
    counts: dict[str, dict[str, int]] = {r: {s: 0 for s in _REGIMES} for r in _REGIMES}
    for i in range(len(regimes) - 1):
        frm = regimes[i].lower()
        to_ = regimes[i + 1].lower()
        if frm in counts and to_ in counts:
            counts[frm][to_] += 1

    matrix: dict[str, dict[str, float]] = {}
    for frm, row in counts.items():
        total = sum(row.values())
        if total == 0:
            # No data: uniform distribution
            matrix[frm] = {s: 1 / len(_REGIMES) for s in _REGIMES}
        else:
            matrix[frm] = {s: round(row[s] / total, 4) for s in _REGIMES}
    return matrix


def _run_regime_switching(
    result: MonteCarloResult,
    returns: np.ndarray,
    regimes: list[str],
    initial_capital: float,
    n_sims: int,
    ruin_threshold: float,
    rng: np.random.Generator,
) -> None:
    n = len(returns)

    # Build transition matrix
    tm = _build_transition_matrix(regimes)
    result.transition_matrix = tm

    regime_counts = {}
    for r in regimes:
        k = r.lower()
        regime_counts[k] = regime_counts.get(k, 0) + 1
    result.regime_counts = regime_counts

    # Group returns by regime
    regime_returns: dict[str, list[float]] = {r: [] for r in _REGIMES}
    for ret, reg in zip(returns, regimes):
        k = reg.lower()
        if k in regime_returns:
            regime_returns[k].append(float(ret))

    # Fallback: if a regime has no trades, use all returns
    for r in _REGIMES:
        if not regime_returns[r]:
            regime_returns[r] = list(returns)

    regime_arrays = {r: np.array(v) for r, v in regime_returns.items()}

    # Markov probability arrays for transition (normalise to sum=1 exactly)
    tm_probs = {}
    for frm in _REGIMES:
        raw = np.array([tm[frm][s] for s in _REGIMES], dtype=float)
        raw /= raw.sum()
        tm_probs[frm] = (raw, _REGIMES)

    # Run simulations
    equity_mat = np.zeros((n_sims, n + 1))
    equity_mat[:, 0] = initial_capital

    for sim in range(n_sims):
        # Start in a random regime (proportional to base frequencies)
        total_r = sum(regime_counts.values()) or 1
        regime_probs = np.array([regime_counts.get(r, 0) / total_r for r in _REGIMES], dtype=float)
        regime_probs /= regime_probs.sum()
        cur_regime = _REGIMES[rng.choice(len(_REGIMES), p=regime_probs)]

        eq = initial_capital
        for step in range(n):
            arr = regime_arrays[cur_regime]
            ret = float(arr[rng.integers(0, len(arr))])
            eq += ret
            equity_mat[sim, step + 1] = eq

            # Transition to next regime
            probs, labels = tm_probs[cur_regime]
            cur_regime = labels[rng.choice(len(labels), p=probs)]

    finals  = equity_mat[:, -1]
    peak    = np.maximum.accumulate(equity_mat, axis=1)
    dd_pct  = np.where(peak > 0, (equity_mat - peak) / peak * 100, 0.0)
    max_dd  = -dd_pct.min(axis=1)

    pcts = np.percentile(equity_mat, [5, 25, 50, 75, 95], axis=0)
    result.regime_curves_pct = [
        [round(float(v), 2) for v in row] for row in pcts
    ]

    ev_per_trade = (finals - initial_capital) / n
    result.regime_ev_mean    = float(np.mean(ev_per_trade))
    result.regime_ev_ci_low  = float(np.percentile(ev_per_trade, 5))
    result.regime_ev_ci_high = float(np.percentile(ev_per_trade, 95))
    result.regime_dd_p95     = float(np.percentile(max_dd, 95))


# ─── Method 3: Parametric fat-tail slippage ───────────────────────────────────

def _run_fat_tail(
    result: MonteCarloResult,
    trades: list[dict],
    returns: np.ndarray,
    statuses: list[str],
    initial_capital: float,
    n_sims: int,
    sl_pct: float,
    ruin_threshold: float,
    alpha: float,
    scale: float,
    rng: np.random.Generator,
) -> None:
    """
    Model SL slippage as Pareto(alpha, scale * trade_SL_dollar_risk).
    Each trade's SL risk is scaled from its actual entry/sl/qty (never a hardcoded BTC price).
    """
    n = len(returns)
    result.slippage_alpha = alpha
    result.slippage_scale = scale

    # Per-trade SL risk in USDT from actual position size
    sl_risks = np.zeros(n, dtype=float)
    for i, t in enumerate(trades):
        entry = float(t.get("entry") or 0.0)
        sl    = float(t.get("sl") or 0.0)
        qty   = float(t.get("qty") or 0.0)
        if entry > 0 and sl > 0 and qty > 0:
            sl_risks[i] = abs(entry - sl) * qty
        elif entry > 0 and qty > 0:
            sl_risks[i] = entry * qty * (sl_pct / 100.0)
        else:
            sl_risks[i] = abs(float(t.get("pnl") or 0.0))

    positive_risks = sl_risks[sl_risks > 0]
    fallback_risk = float(np.median(positive_risks)) if len(positive_risks) else initial_capital * 0.01
    sl_risks = np.where(sl_risks > 0, sl_risks, fallback_risk)

    u = np.clip(rng.uniform(0.0, 1.0, size=(n_sims, n)), 1e-12, 1.0)
    pareto_mult = (1.0 / (u ** (1.0 / alpha)) - 1.0) * scale

    is_loss = np.array([s == "LOSS" for s in statuses], dtype=bool)

    idx   = rng.integers(0, n, size=(n_sims, n))
    draws = returns[idx].copy()

    drawn_is_loss = is_loss[idx]
    drawn_sl_risk = sl_risks[idx]
    draws -= (drawn_sl_risk * pareto_mult) * drawn_is_loss

    # Equity curves
    cum    = np.cumsum(draws, axis=1)
    equity = np.hstack([np.full((n_sims, 1), initial_capital),
                        initial_capital + cum])

    finals = equity[:, -1]
    peak   = np.maximum.accumulate(equity, axis=1)
    dd_pct = np.where(peak > 0, (equity - peak) / peak * 100, 0.0)
    max_dd = -dd_pct.min(axis=1)

    pcts = np.percentile(equity, [5, 25, 50, 75, 95], axis=0)
    result.fat_tail_curves_pct = [
        [round(float(v), 2) for v in row] for row in pcts
    ]

    ev_per_trade = (finals - initial_capital) / n
    result.fat_tail_ev_mean = float(np.mean(ev_per_trade))
    result.fat_tail_dd_p95  = float(np.percentile(max_dd, 95))
    result.fat_tail_ruin_prob = float(
        np.mean((initial_capital - finals) / initial_capital >= ruin_threshold)
    )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _sim_consec_losses(loss_matrix: np.ndarray) -> np.ndarray:
    """
    For each row of a boolean matrix (True=loss), find max consecutive losses.
    Returns shape (n_sims,).
    """
    n_sims, n = loss_matrix.shape
    result = np.zeros(n_sims, dtype=int)
    for i in range(n_sims):
        max_run = cur = 0
        for j in range(n):
            if loss_matrix[i, j]:
                cur += 1
                if cur > max_run:
                    max_run = cur
            else:
                cur = 0
        result[i] = max_run
    return result


def _empty_result(n_sims: int, n_trades: int, initial_capital: float) -> MonteCarloResult:
    return MonteCarloResult(
        n_sims=n_sims, n_trades=n_trades, initial_capital=initial_capital
    )
