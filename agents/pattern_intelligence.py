"""
Pattern Intelligence Agent — 3-Layer System
────────────────────────────────────────────
Layer 1: Structure Understanding  (consolidation, expansion, compression)
Layer 2: Dynamic Pattern Recognition (breakouts, channels, ranges, volatility)
Layer 3: Adaptive Intelligence (pattern quality scoring)
"""
import numpy as np
import pandas as pd
from typing import Optional

from agents.base_agent import BaseAgent
from config import config


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 1 — Structure Understanding
# ──────────────────────────────────────────────────────────────────────────────

def _detect_structure_phase(df: pd.DataFrame, window: int = 20) -> dict:
    """
    Classify current candle structure phase:
      - consolidation: narrow range, low ATR
      - expansion: widening range, increasing ATR
      - compression: ATR shrinking but price coiling
    """
    if len(df) < window + 5:
        return {"phase": "unknown", "atr": None}

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)

    atr_current = tr.iloc[-window:].mean()
    atr_prior = tr.iloc[-(window * 2):-window].mean() if len(df) >= window * 2 else atr_current

    atr_ratio = atr_current / atr_prior if atr_prior > 0 else 1.0

    if atr_ratio < 0.75:
        phase = "compression"
    elif atr_ratio > 1.3:
        phase = "expansion"
    else:
        # Check range width
        recent_range = df["high"].iloc[-window:].max() - df["low"].iloc[-window:].min()
        price_level = df["close"].iloc[-1]
        range_pct = recent_range / price_level
        phase = "consolidation" if range_pct < config.CONSOLIDATION_RANGE_PCT * 2 else "normal"

    return {
        "phase": phase,
        "atr": round(float(atr_current), 2),
        "atr_ratio": round(float(atr_ratio), 3),
    }


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 2 — Dynamic Pattern Recognition
# ──────────────────────────────────────────────────────────────────────────────

def _detect_channel(df: pd.DataFrame, window: int = 30) -> dict:
    """
    Detect ascending/descending channel using linear regression on highs and lows.
    """
    if len(df) < window:
        return {"detected": False, "type": None}

    recent = df.iloc[-window:]
    x = np.arange(len(recent))

    # Fit lines to highs and lows
    high_coef = np.polyfit(x, recent["high"].values, 1)
    low_coef = np.polyfit(x, recent["low"].values, 1)

    # Channel slope (average of both)
    avg_slope = (high_coef[0] + low_coef[0]) / 2
    price_level = df["close"].iloc[-1]
    slope_pct = avg_slope / price_level * 100

    # Channel width consistency check
    channel_widths = recent["high"].values - recent["low"].values
    width_std = channel_widths.std() / channel_widths.mean() if channel_widths.mean() > 0 else 1.0

    # Determine if parallel enough
    slope_diff = abs(high_coef[0] - low_coef[0]) / price_level * 100
    is_channel = slope_diff < 0.05 and width_std < 0.3  # roughly parallel + consistent width

    if not is_channel:
        return {"detected": False, "type": None}

    channel_type = "ascending" if slope_pct > 0.01 else \
                   "descending" if slope_pct < -0.01 else "horizontal"

    # Current channel boundaries
    upper = float(np.polyval(high_coef, len(recent) - 1))
    lower = float(np.polyval(low_coef, len(recent) - 1))

    return {
        "detected": True,
        "type": channel_type,
        "upper_bound": round(upper, 2),
        "lower_bound": round(lower, 2),
        "slope_pct": round(slope_pct, 4),
    }


def _detect_volatility_contraction(df: pd.DataFrame, window: int = 10) -> dict:
    """
    Detect Bollinger Band squeeze or ATR contraction indicating
    coiling before a move.
    """
    if len(df) < 25:
        return {"squeeze": False, "intensity": 0.0}

    close = df["close"]
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()

    bb_width = (2 * std20 / sma20).iloc[-window:]
    bb_width_prior = (2 * std20 / sma20).iloc[-(window + 10):-window]

    if bb_width_prior.empty or bb_width.empty:
        return {"squeeze": False, "intensity": 0.0}

    contraction = float(bb_width.mean()) < float(bb_width_prior.mean()) * 0.7
    intensity = round(1 - (float(bb_width.mean()) / float(bb_width_prior.mean())), 3) if contraction else 0.0
    intensity = max(0.0, min(intensity, 1.0))

    return {"squeeze": contraction, "intensity": intensity}


def _detect_breakout_setup(df: pd.DataFrame, structure: dict, vol_multiplier: float = 1.8) -> dict:
    """
    Breakout setup: price at/near the edge of consolidation zone
    with volume expansion or contraction-then-spike.
    """
    if structure["phase"] not in ("consolidation", "compression"):
        return {"setup": False, "direction": None}

    window = 20
    if len(df) < window:
        return {"setup": False, "direction": None}

    recent = df.iloc[-window:]
    resistance = recent["high"].max()
    support = recent["low"].min()
    current_close = float(df["close"].iloc[-1])

    range_size = resistance - support
    proximity_pct = 0.003  # within 0.3% of key level

    near_resistance = abs(current_close - resistance) / resistance < proximity_pct
    near_support = abs(current_close - support) / support < proximity_pct

    avg_vol = recent["volume"].iloc[:-1].mean()
    last_vol = float(df["volume"].iloc[-1])
    vol_expansion = last_vol > avg_vol * vol_multiplier

    if near_resistance:
        return {
            "setup": True,
            "direction": "bullish",
            "breakout_level": round(resistance, 2),
            "volume_expansion": vol_expansion,
        }
    if near_support:
        return {
            "setup": True,
            "direction": "bearish",
            "breakout_level": round(support, 2),
            "volume_expansion": vol_expansion,
        }
    return {"setup": False, "direction": None}


# ──────────────────────────────────────────────────────────────────────────────
# LAYER 3 — Pattern Quality Scoring
# ──────────────────────────────────────────────────────────────────────────────

def _score_pattern_quality(
    structure: dict,
    channel: dict,
    volatility: dict,
    breakout: dict,
) -> float:
    """
    Composite quality score [0..1] for the current pattern setup.
    """
    score = 0.0

    # Compression or consolidation = prime setup phase
    if structure["phase"] == "compression":
        score += 0.35
    elif structure["phase"] == "consolidation":
        score += 0.25

    # Channel detected adds clarity
    if channel["detected"]:
        score += 0.2

    # Volatility squeeze = imminent move likely
    if volatility["squeeze"]:
        score += 0.2 * (1 + volatility["intensity"])

    # Breakout setup near key level
    if breakout["setup"]:
        score += 0.25
        if breakout.get("volume_expansion"):
            score += 0.1

    return round(min(score, 1.0), 3)


class PatternIntelligenceAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("pattern", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        df = self.store.get_candles("15m")
        if df.empty or len(df) < 30:
            return {"error": "insufficient data", "confidence": 0.0}

        # Layer 1
        structure = _detect_structure_phase(df)

        # Layer 2
        channel = _detect_channel(df)
        volatility = _detect_volatility_contraction(df)
        breakout = _detect_breakout_setup(df, structure)

        # Layer 3
        quality_score = _score_pattern_quality(structure, channel, volatility, breakout)

        return {
            "structure_phase": structure["phase"],
            "atr": structure["atr"],
            "atr_ratio": structure.get("atr_ratio"),
            "channel": channel,
            "volatility_squeeze": volatility,
            "breakout_setup": breakout,
            "pattern_quality_score": quality_score,
            "confidence": quality_score,
            "intent": self._intent(structure, breakout, volatility),
        }

    def _intent(self, structure: dict, breakout: dict, volatility: dict) -> str:
        if volatility["squeeze"] and volatility["intensity"] > 0.3:
            return "high_compression_imminent_move"
        if breakout["setup"] and breakout.get("volume_expansion"):
            dir_ = breakout.get("direction", "unknown")
            return f"confirmed_breakout_setup_{dir_}"
        if breakout["setup"]:
            return f"potential_breakout_setup_{breakout.get('direction', 'unknown')}"
        if structure["phase"] == "expansion":
            return "expansion_phase_trend_continuation"
        if structure["phase"] == "consolidation":
            return "consolidation_awaiting_resolution"
        return f"structure_{structure['phase']}"
