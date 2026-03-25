"""
Indicator Agent
───────────────
Computes:
  RSI, MACD, EMA(20/50/200), VWAP
Detects:
  Crossovers, divergences, momentum shifts
"""
import pandas as pd
import numpy as np
import ta

from agents.base_agent import BaseAgent


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series) -> tuple:
    ema12 = _ema(series, 12)
    ema26 = _ema(series, 26)
    macd_line = ema12 - ema26
    signal_line = _ema(macd_line, 9)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _vwap(df: pd.DataFrame) -> pd.Series:
    """Session VWAP (reset daily — using rolling since we don't have session info)."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cumvol = df["volume"].cumsum()
    cumtpvol = (typical * df["volume"]).cumsum()
    return cumtpvol / cumvol


def _detect_rsi_divergence(df: pd.DataFrame, rsi: pd.Series, lookback: int = 10) -> str:
    """
    Detect bullish/bearish RSI divergence over last `lookback` candles.
    Bullish: price makes lower low but RSI makes higher low.
    Bearish: price makes higher high but RSI makes lower high.
    """
    prices = df["close"].iloc[-lookback:]
    rsi_vals = rsi.iloc[-lookback:]

    price_min_idx = prices.idxmin()
    price_max_idx = prices.idxmax()
    rsi_at_price_min = rsi_vals.loc[price_min_idx] if price_min_idx in rsi_vals.index else None
    rsi_at_price_max = rsi_vals.loc[price_max_idx] if price_max_idx in rsi_vals.index else None

    price_end = prices.iloc[-1]
    rsi_end = rsi_vals.iloc[-1]

    # Bullish divergence
    if price_end < float(prices.iloc[0]) and rsi_end > float(rsi_vals.iloc[0]):
        return "bullish_divergence"
    # Bearish divergence
    if price_end > float(prices.iloc[0]) and rsi_end < float(rsi_vals.iloc[0]):
        return "bearish_divergence"
    return "none"


class IndicatorAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("indicators", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        df = self.store.get_candles("15m")
        if df.empty or len(df) < 50:
            return {"error": "insufficient data", "confidence": 0.0}

        close = df["close"]

        # EMAs
        ema20 = _ema(close, 20)
        ema50 = _ema(close, 50)
        ema200 = _ema(close, 200) if len(df) >= 200 else pd.Series([None] * len(df), index=df.index)

        # RSI
        rsi = _rsi(close)

        # MACD
        macd_line, signal_line, histogram = _macd(close)

        # VWAP
        vwap = _vwap(df)

        # Current values
        current_price = float(close.iloc[-1])
        curr_rsi = float(rsi.iloc[-1])
        curr_macd = float(macd_line.iloc[-1])
        curr_signal = float(signal_line.iloc[-1])
        curr_hist = float(histogram.iloc[-1])
        prev_hist = float(histogram.iloc[-2]) if len(histogram) >= 2 else 0.0
        curr_ema20 = float(ema20.iloc[-1])
        curr_ema50 = float(ema50.iloc[-1])
        curr_ema200 = float(ema200.iloc[-1]) if ema200.iloc[-1] is not None else None
        curr_vwap = float(vwap.iloc[-1])

        # Signals
        ema20_above_50 = curr_ema20 > curr_ema50
        price_above_ema20 = current_price > curr_ema20
        price_above_ema50 = current_price > curr_ema50
        price_above_vwap = current_price > curr_vwap

        # MACD crossover
        prev_macd = float(macd_line.iloc[-2]) if len(macd_line) >= 2 else curr_macd
        prev_sig = float(signal_line.iloc[-2]) if len(signal_line) >= 2 else curr_signal
        macd_cross = "bullish" if (prev_macd < prev_sig and curr_macd > curr_signal) else \
                     "bearish" if (prev_macd > prev_sig and curr_macd < curr_signal) else "none"

        # EMA crossover (20 / 50)
        ema_cross = "none"
        if len(ema20) >= 2:
            prev_ema20 = float(ema20.iloc[-2])
            prev_ema50 = float(ema50.iloc[-2])
            if prev_ema20 < prev_ema50 and curr_ema20 > curr_ema50:
                ema_cross = "golden_cross"
            elif prev_ema20 > prev_ema50 and curr_ema20 < curr_ema50:
                ema_cross = "death_cross"

        # RSI state
        rsi_state = "overbought" if curr_rsi > 70 else "oversold" if curr_rsi < 30 else \
                    "bullish_momentum" if curr_rsi > 55 else \
                    "bearish_momentum" if curr_rsi < 45 else "neutral"

        # Divergence
        divergence = _detect_rsi_divergence(df, rsi)

        # Histogram momentum shift
        hist_momentum = "increasing" if curr_hist > prev_hist else "decreasing"

        # Confidence score
        bullish_signals = sum([
            ema20_above_50,
            price_above_ema20,
            price_above_vwap,
            macd_cross == "bullish",
            ema_cross == "golden_cross",
            rsi_state in ("bullish_momentum",),
            divergence == "bullish_divergence",
        ])
        bearish_signals = sum([
            not ema20_above_50,
            not price_above_ema20,
            not price_above_vwap,
            macd_cross == "bearish",
            ema_cross == "death_cross",
            rsi_state in ("bearish_momentum",),
            divergence == "bearish_divergence",
        ])
        total = bullish_signals + bearish_signals
        confidence = round(max(bullish_signals, bearish_signals) / total if total else 0, 3)

        bias = "bullish" if bullish_signals > bearish_signals else \
               "bearish" if bearish_signals > bullish_signals else "neutral"

        return {
            "rsi": round(curr_rsi, 2),
            "rsi_state": rsi_state,
            "macd": round(curr_macd, 4),
            "macd_signal": round(curr_signal, 4),
            "macd_histogram": round(curr_hist, 4),
            "macd_cross": macd_cross,
            "histogram_momentum": hist_momentum,
            "ema20": round(curr_ema20, 2),
            "ema50": round(curr_ema50, 2),
            "ema200": round(curr_ema200, 2) if curr_ema200 else None,
            "vwap": round(curr_vwap, 2),
            "price_above_ema20": price_above_ema20,
            "price_above_ema50": price_above_ema50,
            "price_above_vwap": price_above_vwap,
            "ema_cross": ema_cross,
            "divergence": divergence,
            "bias": bias,
            "confidence": confidence,
            "intent": self._intent(bias, macd_cross, divergence, rsi_state),
        }

    def _intent(self, bias, macd_cross, divergence, rsi_state) -> str:
        if bias == "bullish" and macd_cross == "bullish":
            return "strong_bullish_indicator_confluence"
        if bias == "bearish" and macd_cross == "bearish":
            return "strong_bearish_indicator_confluence"
        if divergence == "bullish_divergence":
            return "potential_bullish_reversal_divergence"
        if divergence == "bearish_divergence":
            return "potential_bearish_reversal_divergence"
        if rsi_state == "oversold":
            return "rsi_oversold_watch_for_bounce"
        if rsi_state == "overbought":
            return "rsi_overbought_watch_for_pullback"
        return f"indicator_bias_{bias}"
