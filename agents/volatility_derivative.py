"""
Volatility Derivative Agent
────────────────────────────
Uses the mathematical first-derivative (Δprice per bar) to measure
raw price velocity, then:

  1. volatility  = |derivative|  — magnitude of each bar's move
  2. vol_smooth  = EMA/SMA(volatility, smooth_period)
  3. peaks       = rolling_max(vol_smooth, peak_lookback)
     lows        = rolling_min(vol_smooth, peak_lookback)
  4. avg_peak    = EMA/SMA(peaks, avg_period)
     avg_low     = EMA/SMA(lows,  avg_period)
  5. BUY  — vol_smooth crosses ABOVE avg_peak  (volatility expanding past its own peak avg)
     SELL — vol_smooth crosses BELOW avg_low   (volatility collapsing below its own low avg)

TP: 5–10 USD (default 7.5)  |  SL: 30–40 USD (default 35)
For BTC/USDT, 1 "pip" = $1 USD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ─── Internal TA helpers (self-contained, no circular imports) ────────────────

def _ema(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    k = 2.0 / (length + 1)
    mask = ~np.isnan(src)
    first = int(np.argmax(mask)) if mask.any() else n
    if n - first < length:
        return out
    out[first + length - 1] = float(np.nanmean(src[first: first + length]))
    for i in range(first + length, n):
        out[i] = src[i] * k + out[i - 1] * (1 - k)
    return out


def _sma(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        out[i] = float(np.nanmean(src[i - length + 1: i + 1]))
    return out


def _rolling_max(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        window = src[i - length + 1: i + 1]
        if not np.all(np.isnan(window)):
            out[i] = float(np.nanmax(window))
    return out


def _rolling_min(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        window = src[i - length + 1: i + 1]
        if not np.all(np.isnan(window)):
            out[i] = float(np.nanmin(window))
    return out


# ─── Public API ───────────────────────────────────────────────────────────────

def analyse(
    df: pd.DataFrame,
    smooth_period: int = 10,
    use_ema: bool = True,
    peak_lookback: int = 14,
    avg_period: int = 7,
    tp_pips: float = 300.0,
    sl_pips: float = 120.0,
) -> dict:
    """
    Run the volatility-derivative strategy against an OHLCV DataFrame.

    Parameters
    ----------
    df            : OHLCV DataFrame with DatetimeIndex
    smooth_period : EMA/SMA period applied to the |derivative| volatility
    use_ema       : True → use EMA, False → use SMA
    peak_lookback : rolling window length to locate peaks and lows
    avg_period    : window to average those peaks / lows
    tp_pips       : take-profit distance in USD (recommended 5–10)
    sl_pips       : stop-loss distance in USD  (recommended 30–40)

    Returns
    -------
    {
      signal, entry, tp, sl,
      params,
      signals_history: [...last 50 crossover signals...],
      series: { derivative, volatility, vol_smooth, avg_peak, avg_low }
    }
    """
    if df.empty:
        return {"error": "No candle data"}

    close = df["close"].values.astype(float)
    timestamps = [int(pd.Timestamp(t).timestamp()) for t in df.index]
    n = len(close)

    smooth = _ema if use_ema else _sma

    # ── Step 1: first derivative of close (Δprice per bar) ──────────────────
    derivative = np.full(n, np.nan)
    derivative[1:] = np.diff(close)          # close[i] - close[i-1]

    # ── Step 2: volatility = |derivative| ───────────────────────────────────
    volatility = np.abs(derivative)

    # ── Step 3: smooth the volatility signal ────────────────────────────────
    vol_smooth = smooth(volatility, smooth_period)

    # ── Step 4: rolling peaks & lows of the smoothed signal ─────────────────
    peaks = _rolling_max(vol_smooth, peak_lookback)
    lows  = _rolling_min(vol_smooth, peak_lookback)

    # ── Step 5: average those peaks / lows ──────────────────────────────────
    avg_peak = smooth(peaks, avg_period)
    avg_low  = smooth(lows,  avg_period)

    # ── Step 6: crossover signals ────────────────────────────────────────────
    signals_history: list[dict] = []

    for i in range(1, n):
        vs_cur  = vol_smooth[i];    vs_prev  = vol_smooth[i - 1]
        ap_cur  = avg_peak[i];      ap_prev  = avg_peak[i - 1]
        al_cur  = avg_low[i];       al_prev  = avg_low[i - 1]

        if any(np.isnan(v) for v in (vs_cur, vs_prev, ap_cur, ap_prev, al_cur, al_prev)):
            continue

        entry_p = float(close[i])

        # Crossover: vol_smooth crosses ABOVE avg_peak → BUY
        if vs_cur > ap_cur and vs_prev <= ap_prev:
            signals_history.append({
                "ts":     timestamps[i],
                "action": "BUY",
                "price":  entry_p,
                "tp":     round(entry_p + tp_pips, 2),
                "sl":     round(entry_p - sl_pips, 2),
                "label":  "VOL_DERIV_BUY",
            })

        # Crossunder: vol_smooth crosses BELOW avg_low → SELL
        elif vs_cur < al_cur and vs_prev >= al_prev:
            signals_history.append({
                "ts":     timestamps[i],
                "action": "SELL",
                "price":  entry_p,
                "tp":     round(entry_p - tp_pips, 2),
                "sl":     round(entry_p + sl_pips, 2),
                "label":  "VOL_DERIV_SELL",
            })

    # ── Step 7: current bar state ────────────────────────────────────────────
    last = n - 1
    vs_last = vol_smooth[last]
    ap_last = avg_peak[last]
    al_last = avg_low[last]

    current_signal = "HOLD"
    if not any(np.isnan(v) for v in (vs_last, ap_last, al_last)):
        if vs_last > ap_last:
            current_signal = "BUY"
        elif vs_last < al_last:
            current_signal = "SELL"

    entry_price = float(close[last])
    if current_signal == "BUY":
        tp_price = round(entry_price + tp_pips, 2)
        sl_price = round(entry_price - sl_pips, 2)
    elif current_signal == "SELL":
        tp_price = round(entry_price - tp_pips, 2)
        sl_price = round(entry_price + sl_pips, 2)
    else:
        tp_price = None
        sl_price = None

    # ── Build chart series ───────────────────────────────────────────────────
    def to_pts(arr: np.ndarray) -> list[dict]:
        return [
            {"time": timestamps[i], "value": round(float(arr[i]), 6)}
            for i in range(n) if not np.isnan(arr[i])
        ]

    return {
        "signal":          current_signal,
        "entry":           entry_price,
        "tp":              tp_price,
        "sl":              sl_price,
        "params": {
            "smooth_period": smooth_period,
            "use_ema":       use_ema,
            "peak_lookback": peak_lookback,
            "avg_period":    avg_period,
            "tp_pips":       tp_pips,
            "sl_pips":       sl_pips,
        },
        "signals_history": signals_history[-50:],
        "series": {
            "derivative": to_pts(derivative),
            "volatility": to_pts(volatility),
            "vol_smooth": to_pts(vol_smooth),
            "avg_peak":   to_pts(avg_peak),
            "avg_low":    to_pts(avg_low),
        },
    }
