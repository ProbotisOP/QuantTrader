"""
Vectorised, causal feature library.

Every function here returns an array aligned to the input, where element ``i``
depends only on rows ``<= i``. That property is what makes a single-pass backtest
equivalent to a bar-by-bar one, so it is tested directly in
``tests/test_features.py`` rather than trusted.

Smoothing convention: Wilder's RMA (alpha = 1/length) is used for RSI, ATR and
ADX, which is what TradingView's ``ta.rsi`` / ``ta.atr`` / ``ta.adx`` use. The
existing Pine executor uses an EMA (alpha = 2/(length+1)) for these, which is why
pasted TradingView strategies produce different numbers there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _s(x) -> pd.Series:
    return x if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float))


def sma(src, length: int) -> np.ndarray:
    if length < 1:
        return np.full(len(_s(src)), np.nan)
    return _s(src).rolling(length, min_periods=length).mean().to_numpy()


def _seed_start(arr: np.ndarray, length: int) -> int:
    """
    Index of the first element with ``length`` valid samples available.

    Recursive smoothers are usually fed the output of another indicator, which
    begins with NaNs. Seeding from ``arr[:length]`` without skipping them makes
    the seed NaN and silently blanks the entire output.
    """
    valid = np.flatnonzero(~np.isnan(arr))
    if valid.size == 0:
        return -1
    first = int(valid[0])
    return first if len(arr) - first >= length else -1


def ema(src, length: int) -> np.ndarray:
    """EMA seeded with an SMA of the first ``length`` valid samples."""
    s = _s(src)
    n = len(s)
    out = np.full(n, np.nan)
    if length < 1 or n < length:
        return out
    arr = s.to_numpy(dtype=float)
    start = _seed_start(arr, length)
    if start < 0:
        return out
    k = 2.0 / (length + 1)
    seed = float(np.nanmean(arr[start:start + length]))
    if np.isnan(seed):
        return out
    out[start + length - 1] = seed
    prev = seed
    for i in range(start + length, n):
        v = arr[i]
        prev = prev if np.isnan(v) else v * k + prev * (1 - k)
        out[i] = prev
    return out


def rma(src, length: int) -> np.ndarray:
    """Wilder's smoothing: alpha = 1/length. Not the same as ema()."""
    s = _s(src)
    n = len(s)
    out = np.full(n, np.nan)
    if length < 1 or n < length:
        return out
    arr = s.to_numpy(dtype=float)
    start = _seed_start(arr, length)
    if start < 0:
        return out
    seed = float(np.nanmean(arr[start:start + length]))
    if np.isnan(seed):
        return out
    out[start + length - 1] = seed
    prev = seed
    a = 1.0 / length
    for i in range(start + length, n):
        v = arr[i]
        prev = prev if np.isnan(v) else prev + a * (v - prev)
        out[i] = prev
    return out


def true_range(high, low, close) -> np.ndarray:
    h, l, c = (np.asarray(x, dtype=float) for x in (high, low, close))
    prev_c = np.r_[np.nan, c[:-1]]
    return np.nanmax(
        np.vstack([h - l, np.abs(h - prev_c), np.abs(l - prev_c)]), axis=0
    )


def atr(high, low, close, length: int = 14) -> np.ndarray:
    return rma(true_range(high, low, close), length)


def atr_pct(high, low, close, length: int = 14) -> np.ndarray:
    """ATR as a percentage of close — comparable across price levels."""
    c = np.asarray(close, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, atr(high, low, close, length) / c * 100.0, np.nan)


def rsi(src, length: int = 14) -> np.ndarray:
    """Wilder RSI. Matches TradingView's ta.rsi."""
    arr = np.asarray(_s(src), dtype=float)
    delta = np.r_[np.nan, np.diff(arr)]
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    gain[0] = loss[0] = np.nan
    avg_gain = rma(gain[1:], length)
    avg_loss = rma(loss[1:], length)
    out = np.full(len(arr), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(avg_loss > 0, avg_gain / avg_loss, np.inf)
        vals = np.where(np.isfinite(rs), 100.0 - 100.0 / (1.0 + rs), 100.0)
    vals = np.where(np.isnan(avg_gain) | np.isnan(avg_loss), np.nan, vals)
    out[1:] = vals
    return out


def stdev(src, length: int) -> np.ndarray:
    """Population standard deviation, matching TradingView's ta.stdev."""
    if length < 1:
        return np.full(len(_s(src)), np.nan)
    return _s(src).rolling(length, min_periods=length).std(ddof=0).to_numpy()


def bollinger(src, length: int = 20, mult: float = 2.0):
    """Returns (upper, basis, lower)."""
    basis = sma(src, length)
    sd = stdev(src, length)
    return basis + mult * sd, basis, basis - mult * sd


def bollinger_pctb(src, length: int = 20, mult: float = 2.0) -> np.ndarray:
    """
    Position within the bands: 0 at the lower band, 1 at the upper.

    Scale-free, so a threshold means the same thing at $30k and $120k — unlike a
    raw distance in dollars.
    """
    upper, _basis, lower = bollinger(src, length, mult)
    width = upper - lower
    arr = np.asarray(_s(src), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(width > 0, (arr - lower) / width, np.nan)


def keltner(high, low, close, length: int = 20, mult: float = 2.0, atr_len: int = 14):
    basis = ema(close, length)
    a = atr(high, low, close, atr_len)
    return basis + mult * a, basis, basis - mult * a


def donchian(high, low, length: int = 20):
    """
    Rolling channel over the PREVIOUS ``length`` bars, excluding the current one.

    Excluding the current bar is deliberate: a breakout test against a channel
    that already contains today's high can never trigger, and including it is a
    classic off-by-one that silently kills the signal.
    """
    h = pd.Series(np.asarray(high, dtype=float))
    l = pd.Series(np.asarray(low, dtype=float))
    upper = h.shift(1).rolling(length, min_periods=length).max().to_numpy()
    lower = l.shift(1).rolling(length, min_periods=length).min().to_numpy()
    return upper, lower, (upper + lower) / 2.0


def adx(high, low, close, length: int = 14):
    """Returns (adx, plus_di, minus_di), Wilder-smoothed."""
    h, l = (np.asarray(x, dtype=float) for x in (high, low))
    up = np.r_[np.nan, np.diff(h)]
    dn = np.r_[np.nan, -np.diff(l)]
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = rma(true_range(high, low, close), length)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(tr > 0, 100.0 * rma(plus_dm, length) / tr, np.nan)
        mdi = np.where(tr > 0, 100.0 * rma(minus_dm, length) / tr, np.nan)
        denom = pdi + mdi
        dx = np.where(denom > 0, 100.0 * np.abs(pdi - mdi) / denom, np.nan)
    return rma(dx, length), pdi, mdi


def log_returns(close) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    out = np.full(len(c), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.log(c[1:] / c[:-1])
    return out


def realized_vol(close, length: int = 20, annualise_bars: int = 0) -> np.ndarray:
    """Rolling stdev of log returns, in percent. Optionally annualised."""
    r = pd.Series(log_returns(close))
    sd = r.rolling(length, min_periods=length).std(ddof=0).to_numpy() * 100.0
    return sd * np.sqrt(annualise_bars) if annualise_bars else sd


def zscore(src, length: int = 50) -> np.ndarray:
    s = _s(src)
    mean = s.rolling(length, min_periods=length).mean()
    sd = s.rolling(length, min_periods=length).std(ddof=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, (s - mean) / sd, np.nan).astype(float)


def percentile_rank(src, length: int = 100) -> np.ndarray:
    """
    Share of the trailing window strictly below the current value, 0..1.

    Used to express "volatility is unusually high *for this market*" without
    hard-coding a level that goes stale as the asset's regime changes.
    """
    s = _s(src)
    return s.rolling(length, min_periods=length).apply(
        lambda w: float(np.mean(w[:-1] < w[-1])) if len(w) > 1 else np.nan, raw=True
    ).to_numpy()


def crossover(a, b) -> np.ndarray:
    """True where a crosses above b on this bar."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def crossunder(a, b) -> np.ndarray:
    return crossover(b, a)
