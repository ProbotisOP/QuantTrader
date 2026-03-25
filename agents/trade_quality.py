"""
Trade Quality Scoring Engine
─────────────────────────────
Scores each potential signal across 6 independent dimensions.
Only top-tier setups pass through to final output.

Dimensions:
  1. Confluence strength     — how many agents agree, weighted by category
  2. Structure clarity       — how well-defined are key levels
  3. Volatility suitability  — ATR in the right range for reliable setups
  4. Entry precision         — entry optimizer quality
  5. Risk/Reward quality     — RR ratio score
  6. Regime match            — is the setup type right for current market regime

Grade map:
  A+ (0.85+)  → top tier, full size
  A  (0.75+)  → high quality, normal size
  B  (0.65+)  → acceptable, reduce size by 30%
  C  (<0.65)  → reject
"""

from agents.base_agent import BaseAgent
from config import config


GRADE_MAP = [
    (0.85, "A+", 1.0),
    (0.75, "A",  1.0),
    (0.65, "B",  0.7),
    (0.00, "C",  0.0),
]


def _grade(score: float) -> tuple:
    for threshold, grade, size_mult in GRADE_MAP:
        if score >= threshold:
            return grade, size_mult
    return "C", 0.0


def score_confluence(confluence_score: float) -> float:
    """Direct mapping — already normalized [0, 1]."""
    return round(min(confluence_score, 1.0), 3)


def score_structure_clarity(structure: dict, current_price: float, atr: float) -> float:
    """
    How well-defined are the key support/resistance levels?
    Clear levels = supports and resistances are well within ATR distance,
    not clustered too close together (no false walls).
    """
    supports = structure.get("key_support", [])
    resistances = structure.get("key_resistance", [])

    if not supports or not resistances or atr == 0:
        return 0.3  # penalty for no levels

    nearest_support = min(abs(current_price - s) for s in supports)
    nearest_resistance = min(abs(current_price - r) for r in resistances)

    # Ideal: nearest support/resistance is 1-3x ATR away
    # Too close (< 0.5 ATR) = levels not meaningful
    # Too far (> 5 ATR) = no nearby structure
    def level_score(dist: float) -> float:
        if dist < atr * 0.5:
            return 0.2
        if dist <= atr * 3:
            return 1.0 - abs(dist / atr - 1.5) / 3.0
        return max(0.0, 1.0 - (dist / atr - 3) / 5)

    support_score = level_score(nearest_support)
    resistance_score = level_score(nearest_resistance)

    return round((support_score + resistance_score) / 2, 3)


def score_volatility_suitability(atr: float, atr_ratio: float, current_price: float) -> float:
    """
    ATR as % of price should be in a tradeable range.
    Too low (< 0.3%) = market too slow, setups won't pay.
    Too high (> 2.5%) = market too chaotic, stops get hunted.
    atr_ratio: current ATR / historical ATR
    """
    if current_price == 0:
        return 0.3

    atr_pct = atr / current_price * 100

    # ATR percentage score
    if 0.4 <= atr_pct <= 1.5:
        atr_pct_score = 1.0
    elif atr_pct < 0.4:
        atr_pct_score = atr_pct / 0.4
    elif atr_pct <= 2.5:
        atr_pct_score = 1.0 - (atr_pct - 1.5) / 2.0
    else:
        atr_pct_score = max(0.0, 1.0 - (atr_pct - 2.5) / 2.0)

    # ATR ratio score — expanding volatility in direction = good, erratic = bad
    if 0.7 <= atr_ratio <= 1.8:
        ratio_score = 1.0
    elif atr_ratio > 2.5:
        ratio_score = 0.3
    elif atr_ratio > 1.8:
        ratio_score = 1.0 - (atr_ratio - 1.8) / 2.0
    else:
        ratio_score = 0.7 + (atr_ratio / 0.7) * 0.3

    return round((atr_pct_score * 0.6 + ratio_score * 0.4), 3)


def score_entry_precision(entry_optimizer: dict) -> float:
    """Entry quality from the entry optimizer.
    Floor of 0.35 — market entry is always available as fallback."""
    return max(0.35, float(entry_optimizer.get("quality", 0.0)))


def score_rr_quality(rr_str: str) -> float:
    """
    Map R:R ratio to a score.
    1:1.5 = 0.5 (minimum acceptable)
    1:2.0 = 0.7
    1:2.5 = 0.85
    1:3.0+ = 1.0
    """
    try:
        rr = float(str(rr_str).split(":")[1])
    except (IndexError, ValueError, AttributeError):
        return 0.0

    if rr >= 3.0:
        return 1.0
    if rr >= 2.5:
        return 0.85
    if rr >= 2.0:
        return 0.70
    if rr >= 1.5:
        return 0.50
    return 0.0


def score_regime_match(
    setup_type: str,      # "breakout" | "continuation" | "mean_reversion" | "reversal"
    regime: str,          # "trending" | "ranging" | "mixed"
    direction: str,
    trend_4h: str,
) -> float:
    """
    Is this setup type appropriate for the current market regime?

    Trending market:
      breakout / continuation in trend direction = excellent
      mean reversion against trend = poor

    Ranging market:
      mean reversion from extremes = excellent
      breakout from range edge = good
      continuation = poor (no trend)
    """
    # Determine setup category
    if setup_type in ("breakout_retest", "immediate"):
        category = "breakout"
    elif setup_type == "pullback":
        category = "continuation"
    else:
        category = "unknown"

    # In trending market
    if regime == "trending":
        aligned = (
            (direction == "LONG" and trend_4h == "bullish") or
            (direction == "SHORT" and trend_4h == "bearish")
        )
        if aligned and category == "continuation":
            return 1.0  # pullback in trend direction = ideal
        if aligned and category == "breakout":
            return 0.85  # breakout with trend = great
        if not aligned and category == "continuation":
            return 0.2  # pullback against trend = bad
        return 0.5

    # In ranging market — favor mean reversion
    if regime == "ranging":
        if category == "breakout":
            return 0.75  # range breakout = fine but watch for fakeout
        if category == "continuation":
            return 0.45  # trend continuation in range = weak
        return 0.6

    # Mixed — neutral
    return 0.55


class TradeQualityAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("trade_quality", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        outputs = self.store.get_all_agent_outputs()
        strategy = outputs.get("strategy", {})
        structure = outputs.get("structure", {})
        pattern = outputs.get("pattern", {})
        entry_opt = outputs.get("entry_optimizer", {})
        adaptive = outputs.get("adaptive_confidence", {})

        current_price = self.store.get_price()
        if current_price == 0:
            return {"grade": "C", "score": 0.0, "confidence": 0.0, "reject": True}

        direction = strategy.get("signal") or strategy.get("direction_considered") or "LONG"
        if direction == "WAIT":
            direction = strategy.get("direction_considered", "LONG")

        confluence_score = strategy.get("confidence", 0.0)
        rr_str = strategy.get("risk_reward", "1:0")
        regime = adaptive.get("regime", "mixed")
        trend_4h = structure.get("trend_4h", "ranging")
        atr = pattern.get("atr") or (current_price * 0.005)
        atr_ratio = pattern.get("atr_ratio") or 1.0
        entry_type = entry_opt.get("entry_type", "wait")

        # Score each dimension
        s_confluence = score_confluence(confluence_score)
        s_structure = score_structure_clarity(structure, current_price, float(atr))
        s_volatility = score_volatility_suitability(float(atr), float(atr_ratio), current_price)
        s_entry = score_entry_precision(entry_opt)
        s_rr = score_rr_quality(rr_str)
        s_regime = score_regime_match(entry_type, regime, direction, trend_4h)

        # Weighted composite
        weights = {
            "confluence": 0.30,
            "structure":  0.20,
            "volatility": 0.15,
            "entry":      0.15,
            "rr":         0.12,
            "regime":     0.08,
        }
        composite = (
            s_confluence  * weights["confluence"]  +
            s_structure   * weights["structure"]   +
            s_volatility  * weights["volatility"]  +
            s_entry       * weights["entry"]       +
            s_rr          * weights["rr"]          +
            s_regime      * weights["regime"]
        )
        composite = round(composite, 3)

        grade, size_multiplier = _grade(composite)
        reject = grade == "C"

        return {
            "score": composite,
            "grade": grade,
            "size_multiplier": size_multiplier,
            "reject": reject,
            "breakdown": {
                "confluence": round(s_confluence, 3),
                "structure_clarity": round(s_structure, 3),
                "volatility_suitability": round(s_volatility, 3),
                "entry_precision": round(s_entry, 3),
                "rr_quality": round(s_rr, 3),
                "regime_match": round(s_regime, 3),
            },
            "confidence": composite,
            "intent": f"quality_{grade}_{composite:.2f}_regime_{regime}",
        }
