"""
Volatility estimators, because a stop is a statement about volatility.

A fixed percentage stop is a bet that volatility is constant. It never is: 4h
BTCUSDT true range has spent this year anywhere between 0.6% and 6% of price, so
a 3.83% stop is a 6-sigma stop in a quiet week and a coin flip in a violent one.
The same fixed stop therefore silently changes the strategy's hit rate, its
expectancy and its trade frequency as the regime moves — which makes any measured
edge unreproducible.

So barriers here are quoted in sigma, not in percent, and the estimators below
turn bars into a per-bar sigma of log price. All of them are causal: the value at
index ``i`` uses only bars ``<= i``, so a signal taken at the close of bar ``i``
and filled at the open of ``i + 1`` cannot see its own future.

Which estimator to use:

* :func:`ewma_sigma` — reacts fast, the RiskMetrics standard, uses closes only.
* :func:`yang_zhang_sigma` — the efficient one. Uses the whole bar (open, high,
  low, close), handles overnight gaps, and is drift-independent. Measured on
  simulated diffusion paths it is ~7x more efficient than close-to-close at the
  same 20-bar window (estimator variance; ~2.7x in sigma terms), which matters
  because barrier distances are proportional to sigma, so noise in sigma is noise
  in every trade's geometry. Caveat inherent to all range estimators: a bar's
  observed high and low understate a continuous path's extremes, so they read
  low when a bar contains few trades — ~2% at 2,000 ticks a bar, ~12% at 40.
* :func:`atr_pct` — not a sigma, but what traders and TradingView actually quote,
  kept so configuration can be expressed in the units people think in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_LN2 = float(np.log(2.0))


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def log_returns(close) -> np.ndarray:
    """Bar-to-bar log returns; ``[0]`` is NaN because there is no prior bar."""
    c = _arr(close)
    out = np.full(c.size, np.nan)
    if c.size > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[1:] = np.log(c[1:] / c[:-1])
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Estimators
# ══════════════════════════════════════════════════════════════════════════════

def ewma_sigma(close, lam: float = 0.94, warmup: int = 20) -> np.ndarray:
    """
    Exponentially weighted per-bar sigma of log returns.

    ``sigma2_i = lam * sigma2_{i-1} + (1 - lam) * r_i^2``, seeded with the sample
    variance of the first ``warmup`` returns. ``lam = 0.94`` is RiskMetrics' daily
    default (a ~33-bar effective memory); lower it for faster adaptation.
    """
    if not 0.0 < lam < 1.0:
        raise ValueError("lam must be in (0, 1)")
    r = log_returns(close)
    n = r.size
    out = np.full(n, np.nan)
    valid = np.flatnonzero(~np.isnan(r))
    if valid.size < max(2, warmup):
        return out
    seed_idx = valid[:warmup]
    var = float(np.nanvar(r[seed_idx], ddof=1))
    out[seed_idx[-1]] = np.sqrt(var)
    for i in range(seed_idx[-1] + 1, n):
        ri = r[i]
        if not np.isnan(ri):
            var = lam * var + (1.0 - lam) * ri * ri
        out[i] = np.sqrt(var)
    return out


def parkinson_sigma(high, low, length: int = 20) -> np.ndarray:
    """
    High-low range estimator: ``sigma2 = mean(ln(H/L)^2) / (4 ln 2)``.

    Ignores the open and close, so it misses gap risk, but it is unbiased for a
    driftless diffusion and much tighter than close-to-close.
    """
    h, l = _arr(high), _arr(low)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log(h / l) ** 2
    var = pd.Series(hl).rolling(length, min_periods=length).mean().to_numpy() / (4.0 * _LN2)
    return np.sqrt(np.maximum(var, 0.0))


def rogers_satchell_sigma(open_, high, low, close, length: int = 20) -> np.ndarray:
    """
    Rogers-Satchell: range-based and, unlike Parkinson, unbiased under drift.

    ``ln(H/C) ln(H/O) + ln(L/C) ln(L/O)`` averaged over the window.
    """
    o, h, l, c = _arr(open_), _arr(high), _arr(low), _arr(close)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = (np.log(h / c) * np.log(h / o)) + (np.log(l / c) * np.log(l / o))
    var = pd.Series(term).rolling(length, min_periods=length).mean().to_numpy()
    return np.sqrt(np.maximum(var, 0.0))


def yang_zhang_sigma(open_, high, low, close, length: int = 20) -> np.ndarray:
    """
    Yang-Zhang per-bar sigma — overnight gap + open-to-close + Rogers-Satchell.

    ``sigma2 = sigma2_gap + k sigma2_oc + (1 - k) sigma2_rs`` with
    ``k = 0.34 / (1.34 + (n + 1) / (n - 1))``, the weighting that minimises
    estimator variance. This is the default sigma for barrier sizing: it is the
    only common estimator that is both drift-independent and gap-aware, and a
    crypto perp gaps on every funding shock.
    """
    if length < 2:
        raise ValueError("length must be >= 2")
    o, h, l, c = _arr(open_), _arr(high), _arr(low), _arr(close)
    n = o.size
    if n == 0:
        return np.full(0, np.nan)
    prev_c = np.r_[np.nan, c[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.log(o / prev_c)          # overnight / inter-bar jump
        oc = np.log(c / o)                # within-bar move
    roll = lambda a: pd.Series(a).rolling(length, min_periods=length).var(ddof=1).to_numpy()
    var_gap, var_oc = roll(gap), roll(oc)
    var_rs = rogers_satchell_sigma(o, h, l, c, length) ** 2
    k = 0.34 / (1.34 + (length + 1) / (length - 1))
    var = var_gap + k * var_oc + (1.0 - k) * var_rs
    return np.sqrt(np.maximum(var, 0.0))


def true_range(high, low, close) -> np.ndarray:
    """Wilder's true range; ``[0]`` falls back to the bar's own range."""
    h, l, c = _arr(high), _arr(low), _arr(close)
    prev = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    if tr.size:
        tr[0] = h[0] - l[0]
    return tr


def atr_pct(high, low, close, length: int = 14) -> np.ndarray:
    """Wilder ATR as a percent of close — the unit TradingView users quote."""
    tr = true_range(high, low, close)
    c = _arr(close)
    n = tr.size
    out = np.full(n, np.nan)
    if n < length:
        return out
    out[length - 1] = float(np.nanmean(tr[:length]))
    for i in range(length, n):
        out[i] = (out[i - 1] * (length - 1) + tr[i]) / length
    with np.errstate(divide="ignore", invalid="ignore"):
        return out / c * 100.0


# ══════════════════════════════════════════════════════════════════════════════
# Scaling and regime
# ══════════════════════════════════════════════════════════════════════════════

def sigma_horizon(sigma_bar, bars: float) -> np.ndarray:
    """Square-root-of-time scaling to a multi-bar horizon."""
    if bars < 0:
        raise ValueError("bars must not be negative")
    return _arr(sigma_bar) * np.sqrt(bars)


def vol_percentile(sigma, lookback: int = 250) -> np.ndarray:
    """
    Where the current sigma sits in its own trailing distribution, in [0, 1].

    The regime coordinate. Barrier *distances* follow sigma automatically, but
    hit rates do not: mean reversion and momentum swap places between quiet and
    violent regimes, so any measured edge has to be conditioned on this rather
    than pooled across all of history.
    """
    s = pd.Series(_arr(sigma))
    return s.rolling(lookback, min_periods=max(20, lookback // 5)).apply(
        lambda w: float((w[:-1] <= w[-1]).mean()) if w.size > 1 else np.nan,
        raw=True,
    ).to_numpy()
