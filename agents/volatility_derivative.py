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

from timeutils import epoch_seconds


# ─── Internal TA helpers ──────────────────────────────────────────────────────

def _ema(src: np.ndarray, length: int) -> np.ndarray:
    """
    Exponential moving average, seeded with an SMA of the first ``length``
    valid samples (TradingView's ``ta.ema`` seeding).

    Interior NaNs hold the previous EMA value instead of poisoning the whole
    remaining series, which is what the naive recurrence used to do.
    """
    n   = len(src)
    out = np.full(n, np.nan)
    if length < 1 or n == 0:
        return out
    k   = 2.0 / (length + 1)
    mask  = ~np.isnan(src)
    first = int(np.argmax(mask)) if mask.any() else n
    if n - first < length:
        return out
    out[first + length - 1] = float(np.nanmean(src[first: first + length]))
    for i in range(first + length, n):
        prev = out[i - 1]
        if np.isnan(src[i]):
            out[i] = prev
        else:
            out[i] = src[i] * k + prev * (1 - k)
    return out


def _rolling(src: np.ndarray, length: int, how: str) -> np.ndarray:
    """
    NaN-skipping rolling reduction, vectorised via pandas.

    Matches the previous hand-rolled loops exactly: the first ``length - 1``
    slots are NaN, every later slot reduces over the trailing ``length`` window
    ignoring NaNs, and an all-NaN window yields NaN.
    """
    n = len(src)
    out = np.full(n, np.nan)
    if length < 1 or n == 0:
        return out
    roll = getattr(pd.Series(src, dtype=float).rolling(length, min_periods=1), how)()
    out[length - 1:] = roll.to_numpy()[length - 1:]
    return out


def _sma(src: np.ndarray, length: int) -> np.ndarray:
    return _rolling(src, length, "mean")


def _rolling_max(src: np.ndarray, length: int) -> np.ndarray:
    return _rolling(src, length, "max")


def _rolling_min(src: np.ndarray, length: int) -> np.ndarray:
    return _rolling(src, length, "min")


# ─── Regime + per-bar state ───────────────────────────────────────────────────

def _regime_at(vol_smooth_i: float, avg_peak_i: float, avg_low_i: float) -> str:
    """Classify one bar. Unknown inputs fall back to ``neutral``."""
    if np.isnan(vol_smooth_i) or np.isnan(avg_peak_i):
        return "neutral"
    if vol_smooth_i > avg_peak_i:
        return "expansion"
    if not np.isnan(avg_low_i) and vol_smooth_i < avg_low_i:
        return "compression"
    return "neutral"


def _bar_state(
    idx:        int,
    close:      np.ndarray,
    vol_smooth: np.ndarray,
    avg_peak:   np.ndarray,
    avg_low:    np.ndarray,
    trend_ema:  np.ndarray,
    derivative: np.ndarray,
    tp_pct:     float,
    sl_pct:     float,
) -> dict:
    """
    Evaluate the signal rules at a single bar index.

    Used for both the confirmed read (last closed bar) and the provisional read
    (forming bar) so the two can never drift apart in logic.
    """
    if idx < 0 or idx >= len(close):
        return {"signal": "HOLD", "regime": "neutral", "entry": None,
                "tp": None, "sl": None}

    vs, ap, al = vol_smooth[idx], avg_peak[idx], avg_low[idx]
    te, d      = trend_ema[idx], derivative[idx]
    price      = float(close[idx])
    regime     = _regime_at(vs, ap, al)

    signal = "HOLD"
    tp = sl = None
    if not any(np.isnan(v) for v in (vs, ap, te, d)) and regime == "expansion":
        if d > 0 and price > te:
            signal = "BUY"
            tp = round(price * (1 + tp_pct / 100), 2)
            sl = round(price * (1 - sl_pct / 100), 2)
        elif d < 0 and price < te:
            signal = "SELL"
            tp = round(price * (1 - tp_pct / 100), 2)
            sl = round(price * (1 + sl_pct / 100), 2)

    return {"signal": signal, "regime": regime, "entry": price, "tp": tp, "sl": sl}


# ─── Public API ───────────────────────────────────────────────────────────────

def analyse(
    df:            pd.DataFrame,
    smooth_period: int   = 10,
    use_ema:       bool  = True,
    peak_lookback: int   = 14,
    avg_period:    int   = 7,
    trend_period:  int   = 50,   # EMA for trend filter
    tp_pct:        float = 0.60, # take-profit as % of entry
    sl_pct:        float = 0.25, # stop-loss   as % of entry
    *,
    last_bar_closed: bool = False,
    max_signals:     int | None = None,
    include_series:  bool = True,
    # Legacy aliases kept so existing API calls don't break
    tp_pips:       float = 0.0,
    sl_pips:       float = 0.0,
) -> dict:
    """
    Run the volatility-derivative strategy against an OHLCV DataFrame.

    Signal rules (all must hold on the same *closed* bar):
      1. Direction filter  — BUY/SELL only on expansion WITH Δclose direction
      2. Kill low-vol SELL — compression zone is watch-only
      3. Trend filter      — EMA(trend_period) gate
      4. Normalised vol    — % move per bar, not raw $
      5. Regime tagging    — expansion / compression / neutral

    Parameters
    ----------
    last_bar_closed
        Whether ``df``'s final row is a *finished* bar. Binance's REST klines
        endpoint returns the still-forming bar as the last row, so the default
        is ``False``: the final row is used for indicator context and for the
        ``provisional`` block, but never produces a confirmed signal. Passing
        ``True`` (backtests, closed-bar feeds) allows the final bar to signal.

        This is the repainting guard. With ``last_bar_closed=True`` on live
        REST data, a signal can appear mid-bar and vanish when the bar closes.
    max_signals
        Truncate ``signals_history`` to the most recent N signals. ``None``
        (default) returns every signal found — the previous hard-coded cap of
        50 silently hid history from ``PaperTrader.replay`` and from callers
        measuring performance over long windows.
    include_series
        Build the chart series in the response. Backtests call ``analyse`` once
        per bar and discard the series, so passing ``False`` there removes the
        dominant cost of a run.

    Returns
    -------
    dict with keys:
      ``signal``          confirmed signal on the last closed bar (BUY/SELL/HOLD)
      ``regime``          regime of the last closed bar
      ``entry``/``tp``/``sl``  levels for ``signal``
      ``provisional``     ``None``, or the unconfirmed read of a forming bar
      ``last_closed_ts``  unix seconds of the bar ``signal`` was derived from
      ``bar_count``       rows received
      ``signals_history`` list of confirmed historical signals
      ``series``          chart series
    """
    if df.empty:
        return {"error": "No candle data"}

    close      = df["close"].values.astype(float)
    open_      = df["open"].values.astype(float)
    timestamps = epoch_seconds(df.index).tolist()
    n          = len(close)

    # Legacy parameter shim: convert $-denominated TP/SL to %-of-entry.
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

    # ── Closed-bar boundary ──────────────────────────────────────────────────
    # Everything at or before `last_closed` is immutable history. Anything after
    # it can still change before the bar finishes, so it must never confirm a
    # signal — that is what caused signals to appear and then vanish.
    last_closed = (n - 1) if last_bar_closed else (n - 2)

    # ── Fix 1, 2, 3, 5: signal generation over settled bars only ─────────────
    signals_history: list[dict] = []

    for i in range(1, last_closed + 1):
        vs_cur  = vol_smooth[i];   vs_prev = vol_smooth[i - 1]
        ap_cur  = avg_peak[i];     ap_prev = avg_peak[i - 1]
        te      = trend_ema[i]
        d       = derivative[i]    # signed price change this bar
        price_i = float(close[i])

        # Skip if any required value is NaN
        if any(np.isnan(v) for v in (vs_cur, vs_prev, ap_cur, ap_prev, te, d)):
            continue

        # Fix 5: regime at this bar
        regime_i = _regime_at(vs_cur, ap_cur, avg_low[i])

        # Fix 1 & 2: only trade on EXPANSION crossover (crossover above avg_peak)
        # Fix 3: direction must agree with trend
        expansion_crossover = (vs_cur > ap_cur) and (vs_prev <= ap_prev)
        if not expansion_crossover:
            continue

        # Entry timing: fill at the next bar's open. A bar's open is immutable
        # once printed, so open_[i + 1] is known information, not look-ahead.
        if i + 1 < n:
            entry_p    = float(open_[i + 1])
            entry_ts   = timestamps[i + 1]
            fill_known = True
        else:
            # Signal on the newest closed bar — the next bar has not printed.
            # The signal close is a placeholder; `fill_known=False` tells the
            # caller to fill at the real next open instead of trusting it.
            entry_p    = price_i
            entry_ts   = timestamps[i]
            fill_known = False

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
            "ts":         entry_ts,       # entry bar timestamp (next open)
            "signal_ts":  timestamps[i],  # expansion bar timestamp (chart marker)
            "action":     action,
            "price":      entry_p,
            "tp":         tp_price,
            "sl":         sl_price,
            "regime":     regime_i,
            "fill_known": fill_known,
            "label":      f"VOL_{action}",
        })

    if max_signals is not None and max_signals >= 0:
        signals_history = signals_history[-max_signals:] if max_signals else []

    # ── State of the last CLOSED bar (this is the authoritative signal) ───────
    confirmed = _bar_state(
        idx=last_closed, close=close, vol_smooth=vol_smooth, avg_peak=avg_peak,
        avg_low=avg_low, trend_ema=trend_ema, derivative=derivative,
        tp_pct=tp_pct, sl_pct=sl_pct,
    )

    # ── State of the forming bar, if there is one — advisory only ─────────────
    provisional = None
    if not last_bar_closed and n >= 2:
        prov = _bar_state(
            idx=n - 1, close=close, vol_smooth=vol_smooth, avg_peak=avg_peak,
            avg_low=avg_low, trend_ema=trend_ema, derivative=derivative,
            tp_pct=tp_pct, sl_pct=sl_pct,
        )
        prov["ts"] = timestamps[n - 1] if n >= 1 else None
        prov["note"] = ("unconfirmed — this bar has not closed and these values "
                        "can still change")
        provisional = prov

    # ── Chart series ──────────────────────────────────────────────────────────
    def to_pts(arr: np.ndarray) -> list[dict]:
        return [
            {"time": timestamps[i], "value": round(float(arr[i]), 6)}
            for i in range(n) if not np.isnan(arr[i])
        ]

    return {
        "signal":          confirmed["signal"],
        "regime":          confirmed["regime"],
        "entry":           confirmed["entry"],
        "tp":              confirmed["tp"],
        "sl":              confirmed["sl"],
        "provisional":     provisional,
        "last_bar_closed": last_bar_closed,
        "last_closed_ts":  timestamps[last_closed] if last_closed >= 0 else None,
        "bar_count":       n,
        "params": {
            "smooth_period": smooth_period,
            "use_ema":       use_ema,
            "peak_lookback": peak_lookback,
            "avg_period":    avg_period,
            "trend_period":  trend_period,
            "tp_pct":        tp_pct,
            "sl_pct":        sl_pct,
        },
        "signals_history": signals_history,
        "series": {
            "derivative": to_pts(derivative),
            "volatility": to_pts(norm_vol),
            "vol_smooth": to_pts(vol_smooth),
            "avg_peak":   to_pts(avg_peak),
            "avg_low":    to_pts(avg_low),
            "trend_ema":  to_pts(trend_ema),
        } if include_series else {},
    }
