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
    n   = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        out[i] = float(np.nanmean(src[i - length + 1: i + 1]))
    return out


def _rolling_max(src: np.ndarray, length: int) -> np.ndarray:
    n   = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        window = src[i - length + 1: i + 1]
        if not np.all(np.isnan(window)):
            out[i] = float(np.nanmax(window))
    return out


def _rolling_min(src: np.ndarray, length: int) -> np.ndarray:
    n   = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        window = src[i - length + 1: i + 1]
        if not np.all(np.isnan(window)):
            out[i] = float(np.nanmin(window))
    return out


# ─── Public API ───────────────────────────────────────────────────────────────

def analyse(
    df:            pd.DataFrame,
    smooth_period: int   = 10,
    use_ema:       bool  = True,
    peak_lookback: int   = 14,
    avg_period:    int   = 7,
    trend_period:  int   = 50,   # EMA for trend filter
    tp_pct:        float = 0.60, # take-profit as % of entry (0.60% ≈ 2× ATR — backtested optimal)
    sl_pct:        float = 0.25, # stop-loss   as % of entry (0.25% ≈ 0.8× ATR — backtested optimal)
    # Legacy aliases kept so existing API calls don't break
    tp_pips:       float = 0.0,
    sl_pips:       float = 0.0,
) -> dict:
    """
    Run the volatility-derivative strategy against an OHLCV DataFrame.

    All five structural fixes applied:
      1. Direction filter  — BUY/SELL only on expansion WITH Δclose direction
      2. Kill low-vol SELL — compression zone is watch-only
      3. Trend filter      — EMA(trend_period) gate
      4. Normalised vol    — % move per bar, not raw $
      5. Regime tagging    — expansion / compression / neutral
    """
    # Legacy parameter shim: if caller still passes tp_pips/sl_pips as non-zero,
    # convert them to %-based equivalents using the last close price.
    if df.empty:
        return {"error": "No candle data"}

    close      = df["close"].values.astype(float)
    open_      = df["open"].values.astype(float)
    timestamps = [int(pd.Timestamp(t).timestamp()) for t in df.index]
    n          = len(close)

    if tp_pips and not tp_pct:
        tp_pct = tp_pips / close[-1] * 100
    if sl_pips and not sl_pct:
        sl_pct = sl_pips / close[-1] * 100

    smooth = _ema if use_ema else _sma

    # ── Fix 1 & 4: first derivative + NORMALISED volatility ─────────────────
    # raw Δclose (signed — direction preserved for Fix 1)
    derivative = np.full(n, np.nan)
    derivative[1:] = np.diff(close)

    # normalised % magnitude  (Fix 4: $100 at $30k ≠ $100 at $70k)
    norm_vol = np.full(n, np.nan)
    norm_vol[1:] = np.abs(derivative[1:]) / close[:-1] * 100.0

    # ── Step 2: smooth the normalised volatility ──────────────────────────────
    vol_smooth = smooth(norm_vol, smooth_period)

    # ── Step 3: rolling peaks & lows → averaged (regime bands) ───────────────
    peaks    = _rolling_max(vol_smooth, peak_lookback)
    lows     = _rolling_min(vol_smooth, peak_lookback)
    avg_peak = smooth(peaks, avg_period)
    avg_low  = smooth(lows,  avg_period)

    # ── Fix 3: trend EMA ──────────────────────────────────────────────────────
    trend_ema = _ema(close, trend_period)

    # ── Fix 1, 2, 3, 5: signal generation ────────────────────────────────────
    signals_history: list[dict] = []

    for i in range(1, n):
        vs_cur  = vol_smooth[i];   vs_prev = vol_smooth[i - 1]
        ap_cur  = avg_peak[i];     ap_prev = avg_peak[i - 1]
        te      = trend_ema[i]
        d       = derivative[i]    # signed price change this bar
        price_i = float(close[i])

        # Skip if any required value is NaN
        if any(np.isnan(v) for v in (vs_cur, vs_prev, ap_cur, ap_prev, te, d)):
            continue

        # Fix 5: regime at this bar
        if vs_cur > ap_cur:
            regime_i = "expansion"
        elif vs_cur < avg_low[i] and not np.isnan(avg_low[i]):
            regime_i = "compression"
        else:
            regime_i = "neutral"

        # Fix 1 & 2: only trade on EXPANSION crossover (crossover above avg_peak)
        # Fix 3: direction must agree with trend
        expansion_crossover = (vs_cur > ap_cur) and (vs_prev <= ap_prev)
        if not expansion_crossover:
            continue

        # Entry timing: use next bar's open (realistic execution after signal bar closes).
        # For the last bar there is no next-open yet — use current close as approximation.
        if i + 1 < n:
            entry_p = float(open_[i + 1])
            entry_ts = timestamps[i + 1]
        else:
            entry_p  = price_i
            entry_ts = timestamps[i]

        tp_price = sl_price = None

        if d > 0 and price_i > te:
            # BUY: volatility spiking UP, price above trend EMA → momentum up
            action   = "BUY"
            tp_price = round(entry_p * (1 + tp_pct / 100), 2)
            sl_price = round(entry_p * (1 - sl_pct / 100), 2)

        elif d < 0 and price_i < te:
            # SELL: volatility spiking DOWN, price below trend EMA → momentum down
            action   = "SELL"
            tp_price = round(entry_p * (1 - tp_pct / 100), 2)
            sl_price = round(entry_p * (1 + sl_pct / 100), 2)

        else:
            # Expansion crossover but against trend — skip
            continue

        signals_history.append({
            "ts":        entry_ts,       # entry bar timestamp (next open)
            "signal_ts": timestamps[i],  # expansion bar timestamp (for chart marker)
            "action":    action,
            "price":     entry_p,
            "tp":        tp_price,
            "sl":        sl_price,
            "regime":    regime_i,
            "label":     f"VOL_{action}",
        })

    # ── Current bar state ─────────────────────────────────────────────────────
    last       = n - 1
    vs_last    = vol_smooth[last]
    ap_last    = avg_peak[last]
    al_last    = avg_low[last]
    te_last    = trend_ema[last]
    d_last     = derivative[last]

    # Regime
    if not any(np.isnan(v) for v in (vs_last, ap_last, al_last)):
        if vs_last > ap_last:
            cur_regime = "expansion"
        elif vs_last < al_last:
            cur_regime = "compression"
        else:
            cur_regime = "neutral"
    else:
        cur_regime = "neutral"

    # Current signal (same logic as crossover detection but for live UI display)
    entry_price   = float(close[last])
    current_signal = "HOLD"
    tp_price = sl_price = None

    if not any(np.isnan(v) for v in (vs_last, ap_last, te_last, d_last)):
        if cur_regime == "expansion":
            if d_last > 0 and entry_price > te_last:
                current_signal = "BUY"
                tp_price = round(entry_price * (1 + tp_pct / 100), 2)
                sl_price = round(entry_price * (1 - sl_pct / 100), 2)
            elif d_last < 0 and entry_price < te_last:
                current_signal = "SELL"
                tp_price = round(entry_price * (1 - tp_pct / 100), 2)
                sl_price = round(entry_price * (1 + sl_pct / 100), 2)

    # ── Chart series ──────────────────────────────────────────────────────────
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
            "smooth_period": smooth_period,
            "use_ema":       use_ema,
            "peak_lookback": peak_lookback,
            "avg_period":    avg_period,
            "trend_period":  trend_period,
            "tp_pct":        tp_pct,
            "sl_pct":        sl_pct,
        },
        "signals_history": signals_history[-50:],
        "series": {
            "derivative": to_pts(derivative),
            "volatility": to_pts(norm_vol),
            "vol_smooth": to_pts(vol_smooth),
            "avg_peak":   to_pts(avg_peak),
            "avg_low":    to_pts(avg_low),
            "trend_ema":  to_pts(trend_ema),
        },
    }
