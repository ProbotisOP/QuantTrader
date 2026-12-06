"""
Volatility Derivative Agent — v2
──────────────────────────────────
Strategy: Volatility Expansion + Direction + Trend Confirmation

Signal logic (all conditions must hold simultaneously):

  BUY  ─ vol_smooth crosses ABOVE avg_peak   (expansion breakout)
          AND  Δclose > 0                     (price moving UP this bar)
          AND  close  > trend_ema             (confirmed uptrend)

  SELL ─ vol_smooth crosses ABOVE avg_peak   (expansion breakout)
          AND  Δclose < 0                     (price moving DOWN this bar)
          AND  close  < trend_ema             (confirmed downtrend)

  HOLD ─ everything else (including low-vol compression zone)

Volatility is NORMALISED (% move per bar) so $100 at $30k ≠ $100 at $70k.
TP / SL are expressed as % of entry price for the same reason.

Regimes (informational, not entry triggers):
  expansion   ─ vol_smooth > avg_peak  (high vol, entries allowed)
  compression ─ vol_smooth < avg_low   (low vol, watch only — no trading)
  neutral     ─ between the two bands
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ─── Internal TA helpers ──────────────────────────────────────────────────────

def _ema(src: np.ndarray, length: int) -> np.ndarray:
    n   = len(src)
    out = np.full(n, np.nan)
    k   = 2.0 / (length + 1)
    mask  = ~np.isnan(src)
    first = int(np.argmax(mask)) if mask.any() else n
    if n - first < length:
        return out
    out[first + length - 1] = float(np.nanmean(src[first: first + length]))
    for i in range(first + length, n):
        out[i] = src[i] * k + out[i - 1] * (1 - k)
    return out


def _sma(src: np.ndarray, length: int) -> np.ndarray:
    if length <= 0 or len(src) < length:
        return np.full(len(src), np.nan)
    return pd.Series(src, dtype=float).rolling(length, min_periods=length).mean().to_numpy()


def _rolling_max(src: np.ndarray, length: int) -> np.ndarray:
    if length <= 0 or len(src) < length:
        return np.full(len(src), np.nan)
    return pd.Series(src, dtype=float).rolling(length, min_periods=length).max().to_numpy()


def _rolling_min(src: np.ndarray, length: int) -> np.ndarray:
    if length <= 0 or len(src) < length:
        return np.full(len(src), np.nan)
    return pd.Series(src, dtype=float).rolling(length, min_periods=length).min().to_numpy()


def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    tr = np.full(n, np.nan)
    if n > 1:
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
        )
    return _ema(tr, length)


def compute_signals(
    close:             np.ndarray,
    open_:             np.ndarray,
    timestamps:        list[int],
    high:              np.ndarray | None = None,
    low:               np.ndarray | None = None,
    smooth_period:     int   = 10,
    use_ema:           bool  = True,
    peak_lookback:     int   = 14,
    avg_period:        int   = 7,
    trend_period:      int   = 50,
    tp_pct:            float = 0.60,
    sl_pct:            float = 0.25,
    use_atr_stops:     bool  = True,
    atr_period:        int   = 14,
    tp_atr_mult:       float = 5.0,
    sl_atr_mult:       float = 2.0,
    use_trend_confirm: bool  = True,
    max_climax_atr:    float = 2.0,
) -> dict:
    """
    Strictly causal O(N) computation of Volatility Derivative v3 series and signals.
    Every indicator at bar i uses only data at indices <= i (zero lookahead).
    """
    close = np.asarray(close, dtype=float)
    open_ = np.asarray(open_, dtype=float)
    n = len(close)
    has_hl = high is not None and low is not None and len(high) == n and len(low) == n
    high_arr = np.asarray(high, dtype=float) if has_hl else np.maximum(open_, close)
    low_arr  = np.asarray(low,  dtype=float) if has_hl else np.minimum(open_, close)
    smooth = _ema if use_ema else _sma

    derivative = np.full(n, np.nan)
    norm_vol   = np.full(n, np.nan)
    if n > 1:
        derivative[1:] = np.diff(close)
        prev = close[:-1]
        norm_vol[1:] = np.where(prev > 0, np.abs(derivative[1:]) / prev * 100.0, np.nan)

    vol_smooth = smooth(norm_vol, smooth_period)
    peaks      = _rolling_max(vol_smooth, peak_lookback)
    lows       = _rolling_min(vol_smooth, peak_lookback)
    avg_peak   = smooth(peaks, avg_period)
    avg_low    = smooth(lows,  avg_period)
    trend_ema  = _ema(close, trend_period)
    fast_period = max(5, round(trend_period * 0.4))
    fast_ema   = _ema(close, fast_period)
    atr_arr    = _atr(high_arr, low_arr, close, atr_period)
    slope_lb   = 5

    regimes: list[str] = ["neutral"] * n
    signals_history: list[dict] = []
    signals_by_bar: dict[int, dict] = {}

    for i in range(1, n):
        vs_cur = vol_smooth[i]
        vs_prev = vol_smooth[i - 1]
        ap_cur = avg_peak[i]
        ap_prev = avg_peak[i - 1]
        al_cur = avg_low[i]
        te = trend_ema[i]
        d = derivative[i]
        price_i = float(close[i])

        if not np.isnan(vs_cur) and not np.isnan(ap_cur):
            if vs_cur > ap_cur:
                regimes[i] = "expansion"
            elif not np.isnan(al_cur) and vs_cur < al_cur:
                regimes[i] = "compression"

        if any(np.isnan(v) for v in (vs_cur, vs_prev, ap_cur, ap_prev, te, d)):
            continue

        if not ((vs_cur > ap_cur) and (vs_prev <= ap_prev)):
            continue

        atr_i = float(atr_arr[i]) if not np.isnan(atr_arr[i]) else 0.0
        if (use_atr_stops or max_climax_atr > 0) and atr_i <= 0:
            continue

        # Anti-climax filter: skip exhaustion bars whose body exceeds max_climax_atr * ATR
        if max_climax_atr > 0 and abs(price_i - float(open_[i])) > atr_i * max_climax_atr:
            continue

        if d > 0 and price_i > te:
            action = "BUY"
        elif d < 0 and price_i < te:
            action = "SELL"
        else:
            continue

        # Trend quality gate: require EMA slope + fast/slow EMA alignment
        if use_trend_confirm:
            if i < slope_lb or np.isnan(trend_ema[i - slope_lb]) or np.isnan(fast_ema[i]):
                continue
            if action == "BUY" and not (te > trend_ema[i - slope_lb] and fast_ema[i] > te):
                continue
            if action == "SELL" and not (te < trend_ema[i - slope_lb] and fast_ema[i] < te):
                continue

        if i + 1 < n:
            entry_p = float(open_[i + 1])
            entry_ts = timestamps[i + 1]
        else:
            entry_p = price_i
            entry_ts = timestamps[i]

        if use_atr_stops and atr_i > 0:
            tp_dist = atr_i * tp_atr_mult
            sl_dist = atr_i * sl_atr_mult
        else:
            tp_dist = entry_p * (tp_pct / 100.0)
            sl_dist = entry_p * (sl_pct / 100.0)

        if action == "BUY":
            tp_price = round(entry_p + tp_dist, 4)
            sl_price = round(entry_p - sl_dist, 4)
        else:
            tp_price = round(entry_p - tp_dist, 4)
            sl_price = round(entry_p + sl_dist, 4)

        sig = {
            "ts":        entry_ts,
            "signal_ts": timestamps[i],
            "bar_idx":   i,
            "action":    action,
            "price":     entry_p,
            "tp":        tp_price,
            "sl":        sl_price,
            "atr":       round(atr_i, 4),
            "tp_dist":   round(tp_dist, 4),
            "sl_dist":   round(sl_dist, 4),
            "regime":    regimes[i],
            "label":     f"VOL_{action}",
        }
        signals_history.append(sig)
        signals_by_bar[i] = sig

    return {
        "derivative":      derivative,
        "norm_vol":        norm_vol,
        "vol_smooth":      vol_smooth,
        "avg_peak":        avg_peak,
        "avg_low":         avg_low,
        "trend_ema":       trend_ema,
        "fast_ema":        fast_ema,
        "atr":             atr_arr,
        "regimes":         regimes,
        "signals_history": signals_history,
        "signals_by_bar":  signals_by_bar,
    }


# ─── Public API ───────────────────────────────────────────────────────────────

def analyse(
    df:                pd.DataFrame,
    smooth_period:     int   = 10,
    use_ema:           bool  = True,
    peak_lookback:     int   = 14,
    avg_period:        int   = 7,
    trend_period:      int   = 50,
    tp_pct:            float = 0.60,
    sl_pct:            float = 0.25,
    use_atr_stops:     bool  = True,
    atr_period:        int   = 14,
    tp_atr_mult:       float = 5.0,
    sl_atr_mult:       float = 2.0,
    use_trend_confirm: bool  = True,
    max_climax_atr:    float = 2.0,
    tp_pips:           float = 0.0,
    sl_pips:           float = 0.0,
) -> dict:
    if df.empty:
        return {"error": "No candle data"}

    close      = df["close"].values.astype(float)
    open_      = df["open"].values.astype(float)
    high       = df["high"].values.astype(float) if "high" in df.columns else None
    low        = df["low"].values.astype(float)  if "low"  in df.columns else None
    timestamps = [int(pd.Timestamp(t).timestamp()) for t in df.index]
    n          = len(close)

    if tp_pips and not tp_pct:
        tp_pct = tp_pips / close[-1] * 100
    if sl_pips and not sl_pct:
        sl_pct = sl_pips / close[-1] * 100

    res = compute_signals(
        close=close,
        open_=open_,
        timestamps=timestamps,
        high=high,
        low=low,
        smooth_period=smooth_period,
        use_ema=use_ema,
        peak_lookback=peak_lookback,
        avg_period=avg_period,
        trend_period=trend_period,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        use_atr_stops=use_atr_stops,
        atr_period=atr_period,
        tp_atr_mult=tp_atr_mult,
        sl_atr_mult=sl_atr_mult,
        use_trend_confirm=use_trend_confirm,
        max_climax_atr=max_climax_atr,
    )

    derivative = res["derivative"]
    norm_vol   = res["norm_vol"]
    vol_smooth = res["vol_smooth"]
    avg_peak   = res["avg_peak"]
    avg_low    = res["avg_low"]
    trend_ema  = res["trend_ema"]
    atr_arr    = res["atr"]
    regimes    = res["regimes"]

    last           = n - 1
    cur_regime     = regimes[last]
    entry_price    = float(close[last])
    current_signal = "HOLD"
    tp_price = sl_price = None

    last_sig = res["signals_by_bar"].get(last)
    if last_sig:
        current_signal = last_sig["action"]
        tp_price       = last_sig["tp"]
        sl_price       = last_sig["sl"]

    def to_pts(arr: np.ndarray) -> list[dict]:
        return [
            {"time": timestamps[i], "value": round(float(arr[i]), 6)}
            for i in range(n) if not np.isnan(arr[i])
        ]

    return {
        "signal":          current_signal,
        "regime":          cur_regime,
        "entry":           entry_price,
        "tp":              tp_price,
        "sl":              sl_price,
        "params": {
            "smooth_period":     smooth_period,
            "use_ema":           use_ema,
            "peak_lookback":     peak_lookback,
            "avg_period":        avg_period,
            "trend_period":      trend_period,
            "tp_pct":            tp_pct,
            "sl_pct":            sl_pct,
            "use_atr_stops":     use_atr_stops,
            "atr_period":        atr_period,
            "tp_atr_mult":       tp_atr_mult,
            "sl_atr_mult":       sl_atr_mult,
            "use_trend_confirm": use_trend_confirm,
            "max_climax_atr":    max_climax_atr,
        },
        "signals_history": res["signals_history"],
        "series": {
            "derivative": to_pts(derivative),
            "volatility": to_pts(norm_vol),
            "vol_smooth": to_pts(vol_smooth),
            "avg_peak":   to_pts(avg_peak),
            "avg_low":    to_pts(avg_low),
            "trend_ema":  to_pts(trend_ema),
            "atr":        to_pts(atr_arr),
        },
    }
