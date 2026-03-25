"""
Adaptive Confidence Engine
──────────────────────────
Replaces the fixed 0.70 threshold with a dynamic value that responds to:

  1. Volatility regime (ATR ratio)
     High volatility  → raise threshold (market is unpredictable)
     Compression      → lower threshold (setup about to resolve)

  2. Trend alignment strength
     Both TFs aligned → lower threshold (trend doing the work)
     Ranging / mixed  → raise threshold (need more proof)

  3. Volume confirmation
     Volume expanding with direction → lower threshold
     Volume flat/contradicting      → neutral / slight raise

Output: {threshold, regime, factors, explanation}
"""

from agents.base_agent import BaseAgent
from config import config


def compute_adaptive_threshold(
    atr_ratio: float,          # current_atr / historical_atr
    trend_4h: str,             # bullish | bearish | ranging
    trend_15m: str,
    volume_spike: bool,
    vol_spike_ratio: float,
    structure_phase: str,      # consolidation | compression | expansion | normal
) -> dict:
    base = config.ADAPTIVE_THRESHOLD_BASE
    factors = {}

    # ── 1. Volatility adjustment ──────────────────────────────────────────
    if atr_ratio >= 2.5:
        vola_adj = +0.15
        factors["volatility"] = f"extreme_volatility (ATR {atr_ratio:.2f}x) → +0.15"
    elif atr_ratio >= 1.8:
        vola_adj = +0.10
        factors["volatility"] = f"high_volatility (ATR {atr_ratio:.2f}x) → +0.10"
    elif atr_ratio >= 1.3:
        vola_adj = +0.05
        factors["volatility"] = f"elevated_volatility (ATR {atr_ratio:.2f}x) → +0.05"
    elif atr_ratio <= 0.55:
        vola_adj = -0.08
        factors["volatility"] = f"compression (ATR {atr_ratio:.2f}x) → -0.08"
    elif atr_ratio <= 0.75:
        vola_adj = -0.04
        factors["volatility"] = f"low_volatility (ATR {atr_ratio:.2f}x) → -0.04"
    else:
        vola_adj = 0.0
        factors["volatility"] = f"normal_volatility (ATR {atr_ratio:.2f}x) → 0"

    # ── 2. Trend alignment adjustment ────────────────────────────────────
    if trend_4h != "ranging" and trend_15m == trend_4h:
        trend_adj = -0.08
        factors["trend"] = f"aligned_{trend_4h} (4H+15m) → -0.08"
    elif trend_4h != "ranging" and trend_15m == "ranging":
        trend_adj = -0.02
        factors["trend"] = f"4H_{trend_4h}_15m_ranging → -0.02"
    elif trend_4h == "ranging" and trend_15m != "ranging":
        trend_adj = +0.04
        factors["trend"] = f"4H_ranging_15m_{trend_15m} → +0.04"
    elif trend_4h == "ranging" and trend_15m == "ranging":
        trend_adj = +0.08
        factors["trend"] = "both_ranging → +0.08"
    else:
        trend_adj = +0.03
        factors["trend"] = "mixed_trend → +0.03"

    # ── 3. Volume / structure adjustment ─────────────────────────────────
    if structure_phase == "compression":
        struct_adj = -0.05
        factors["structure"] = "compression_phase → -0.05"
    elif structure_phase == "expansion" and volume_spike:
        struct_adj = -0.04
        factors["structure"] = f"expansion+volume_spike({vol_spike_ratio:.1f}x) → -0.04"
    elif volume_spike:
        struct_adj = -0.03
        factors["structure"] = f"volume_spike({vol_spike_ratio:.1f}x) → -0.03"
    else:
        struct_adj = 0.0
        factors["structure"] = "no_volume_confirmation → 0"

    raw = base + vola_adj + trend_adj + struct_adj
    threshold = round(
        max(config.ADAPTIVE_THRESHOLD_MIN, min(config.ADAPTIVE_THRESHOLD_MAX, raw)),
        3,
    )

    # Regime label for context-aware strategy
    if trend_4h != "ranging" and trend_15m == trend_4h:
        regime = "trending"
    elif structure_phase in ("consolidation", "compression"):
        regime = "ranging"
    elif trend_4h == "ranging" and trend_15m == "ranging":
        regime = "ranging"
    else:
        regime = "mixed"

    return {
        "threshold": threshold,
        "base": base,
        "adjustments": round(raw - base, 3),
        "regime": regime,
        "factors": factors,
    }


class AdaptiveConfidenceAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("adaptive_confidence", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        pattern = self.store.get_agent_output("pattern") or {}
        structure = self.store.get_agent_output("structure") or {}
        volume = self.store.get_agent_output("volume_whale") or {}

        atr_ratio = pattern.get("atr_ratio") or 1.0
        trend_4h = structure.get("trend_4h", "ranging")
        trend_15m = structure.get("trend_15m", "ranging")
        vol_spike = volume.get("volume_spike", {})
        structure_phase = pattern.get("structure_phase", "normal")

        result = compute_adaptive_threshold(
            atr_ratio=float(atr_ratio),
            trend_4h=trend_4h,
            trend_15m=trend_15m,
            volume_spike=bool(vol_spike.get("spike", False)),
            vol_spike_ratio=float(vol_spike.get("ratio", 1.0)),
            structure_phase=structure_phase,
        )

        return {
            **result,
            "confidence": 1.0,  # this agent always produces a valid output
            "intent": f"dynamic_threshold_{result['threshold']:.2f}_regime_{result['regime']}",
        }
