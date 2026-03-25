"""
Market Structure Agent
─────────────────────
Detects:
  • Trend direction on 4H and 15m
  • HH/HL (uptrend) and LH/LL (downtrend)
  • Break of Structure (BOS)
  • Range vs trending market
"""
import numpy as np
import pandas as pd
from typing import Literal

from agents.base_agent import BaseAgent
from config import config


TrendType = Literal["bullish", "bearish", "ranging"]


def _find_pivots(series: pd.Series, lookback: int) -> tuple[list, list]:
    """Return (swing_highs_idx, swing_lows_idx) using fixed-window pivots."""
    highs, lows = [], []
    for i in range(lookback, len(series) - lookback):
        window = series.iloc[i - lookback: i + lookback + 1]
        if series.iloc[i] == window.max():
            highs.append(i)
        if series.iloc[i] == window.min():
            lows.append(i)
    return highs, lows


def _classify_trend(pivots: list, prices: pd.Series) -> TrendType:
    """
    Classify trend from last 4 pivot points.
    Returns bullish / bearish / ranging.
    """
    if len(pivots) < 4:
        return "ranging"

    vals = [prices.iloc[i] for i in pivots[-4:]]

    # Consecutive higher values → bullish
    if vals[0] < vals[1] < vals[2] < vals[3]:
        return "bullish"
    # Consecutive lower values → bearish
    if vals[0] > vals[1] > vals[2] > vals[3]:
        return "bearish"
    return "ranging"


def _detect_bos(df: pd.DataFrame, pivot_highs: list, pivot_lows: list) -> dict:
    """
    Break of Structure:
    - Bullish BOS: close breaks above last significant high
    - Bearish BOS: close breaks below last significant low
    """
    if not pivot_highs or not pivot_lows:
        return {"detected": False, "direction": None, "level": None}

    last_high_price = df["high"].iloc[pivot_highs[-1]]
    last_low_price = df["low"].iloc[pivot_lows[-1]]
    last_close = df["close"].iloc[-1]

    if last_close > last_high_price:
        return {"detected": True, "direction": "bullish", "level": round(last_high_price, 2)}
    if last_close < last_low_price:
        return {"detected": True, "direction": "bearish", "level": round(last_low_price, 2)}
    return {"detected": False, "direction": None, "level": None}


def _detect_range(df: pd.DataFrame, lookback: int = 20) -> dict:
    """
    Detect consolidation/range: price within narrow band.
    """
    window = df.iloc[-lookback:]
    high_val = window["high"].max()
    low_val = window["low"].min()
    range_pct = (high_val - low_val) / low_val

    in_range = range_pct < config.CONSOLIDATION_RANGE_PCT * 2
    return {
        "in_range": in_range,
        "range_high": round(high_val, 2),
        "range_low": round(low_val, 2),
        "range_pct": round(range_pct * 100, 3),
    }


def _structure_confidence(trend_4h: TrendType, trend_15m: TrendType, bos: dict) -> float:
    """Score how clear the structure signal is."""
    score = 0.0
    if trend_4h != "ranging":
        score += 0.4
    if trend_15m == trend_4h:
        score += 0.3
    if bos["detected"]:
        score += 0.3
    return round(min(score, 1.0), 3)


class MarketStructureAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("structure", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        df_4h = self.store.get_candles("4h")
        df_15m = self.store.get_candles("15m")

        if df_4h.empty or df_15m.empty:
            return {"error": "no data", "confidence": 0.0}

        lb = config.PIVOT_LOOKBACK

        # 4H analysis
        highs_4h, lows_4h = _find_pivots(df_4h["close"], lb)
        trend_4h = _classify_trend(highs_4h + lows_4h, df_4h["close"])

        # Separate HH/HL and LH/LL on 4H
        hh_hl = _classify_trend(highs_4h, df_4h["high"]) if len(highs_4h) >= 4 else "unknown"
        lh_ll = _classify_trend(lows_4h, df_4h["low"]) if len(lows_4h) >= 4 else "unknown"

        # 15M analysis
        highs_15m, lows_15m = _find_pivots(df_15m["close"], lb)
        trend_15m = _classify_trend(highs_15m + lows_15m, df_15m["close"])

        # BOS on 15m
        bos = _detect_bos(df_15m, highs_15m, lows_15m)

        # Range detection
        range_info = _detect_range(df_15m)

        confidence = _structure_confidence(trend_4h, trend_15m, bos)

        # Key levels
        recent_highs = sorted(
            [df_15m["high"].iloc[i] for i in highs_15m[-3:]], reverse=True
        ) if highs_15m else []
        recent_lows = sorted(
            [df_15m["low"].iloc[i] for i in lows_15m[-3:]]
        ) if lows_15m else []

        return {
            "trend_4h": trend_4h,
            "trend_15m": trend_15m,
            "hh_hl_pattern": hh_hl,
            "lh_ll_pattern": lh_ll,
            "bos": bos,
            "range": range_info,
            "key_resistance": recent_highs[:2] if recent_highs else [],
            "key_support": recent_lows[:2] if recent_lows else [],
            "confidence": confidence,
            "intent": self._intent(trend_4h, trend_15m, bos, range_info),
        }

    def _intent(self, trend_4h, trend_15m, bos, range_info) -> str:
        if trend_4h == "bullish" and trend_15m == "bullish":
            return "strong_bullish_alignment"
        if trend_4h == "bearish" and trend_15m == "bearish":
            return "strong_bearish_alignment"
        if range_info["in_range"]:
            return "range_bound_waiting_breakout"
        if bos["detected"]:
            return f"bos_{bos['direction']}_signal"
        if trend_4h == "bullish" and trend_15m != "bullish":
            return "bullish_4h_awaiting_15m_confirmation"
        if trend_4h == "bearish" and trend_15m != "bearish":
            return "bearish_4h_awaiting_15m_confirmation"
        return "unclear_structure"
