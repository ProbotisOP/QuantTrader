"""
Context-Aware Conflict Resolution Engine
──────────────────────────────────────────
Priority order (highest → lowest):
  1. Market Structure (4H HTF)
  2. Order Flow  (CVD delta + OB imbalance + whale)
  3. Volume
  4. Pattern context
  5. Indicators  ← cannot override tiers 1-2

Implements:
  - Conflict detection & resolution
  - Fake breakout identification
  - Resistance proximity awareness
  - Long-side exhaustion detection
  - Breakout validation gate
  - Directional bias output (always present)
"""
from __future__ import annotations


# ──────────────────────────────────────────────────────────────────────────────
# Fake breakout
# ──────────────────────────────────────────────────────────────────────────────

def detect_fake_breakout(structure: dict, volume: dict, current_price: float) -> dict:
    """
    A breakout is 'fake' when price moves through a structural level but
    order flow does NOT confirm:
      - no volume expansion
      - CVD bearish (sellers dominating on the push)
      - OB sell imbalance
      - CVD bearish divergence
      - price barely moved above the level (< 0.3%)
    ≥ 2 conditions → flagged as fake.
    """
    bos = structure.get("bos", {})
    if not bos.get("detected"):
        return {"detected": False}

    bos_direction = bos.get("direction")
    bos_level = float(bos.get("level") or current_price)

    vol_spike   = volume.get("volume_spike", {})
    delta       = volume.get("delta_imbalance", {})
    ob          = volume.get("order_book_imbalance", {})

    if bos_direction == "bullish":
        no_volume      = not vol_spike.get("spike")
        bearish_cvd    = delta.get("delta_bias") == "bearish"
        bearish_ob     = ob.get("bias") == "bearish"
        cvd_divergence = delta.get("divergence") == "bearish_divergence"
        move_pct = (current_price - bos_level) / bos_level * 100 if bos_level > 0 else 0
        weak_move      = move_pct < 0.3

        conditions = [no_volume, bearish_cvd, bearish_ob, cvd_divergence, weak_move]
        count = sum(conditions)
        if count >= 2:
            reasons = []
            if no_volume:      reasons.append("no volume expansion")
            if bearish_cvd:    reasons.append(f"CVD bearish ({delta.get('delta_pct', 0):.1f}%)")
            if bearish_ob:     reasons.append(f"OB sell imbalance ({ob.get('imbalance', 0):.2f})")
            if cvd_divergence: reasons.append("bearish CVD divergence")
            if weak_move:      reasons.append(f"weak move ({move_pct:.2f}% above BOS)")
            return {
                "detected": True,
                "bos_direction": bos_direction,
                "blocked_signal": "LONG",
                "short_setup_possible": count >= 3,
                "reason": " + ".join(reasons),
                "conditions_met": count,
            }

    elif bos_direction == "bearish":
        no_volume   = not vol_spike.get("spike")
        bullish_cvd = delta.get("delta_bias") == "bullish"
        bullish_ob  = ob.get("bias") == "bullish"
        count = sum([no_volume, bullish_cvd, bullish_ob])
        if count >= 2:
            return {
                "detected": True,
                "bos_direction": bos_direction,
                "blocked_signal": "SHORT",
                "short_setup_possible": False,
                "reason": "bearish BOS without order flow confirmation",
                "conditions_met": count,
            }

    return {"detected": False}


# ──────────────────────────────────────────────────────────────────────────────
# Resistance proximity
# ──────────────────────────────────────────────────────────────────────────────

def compute_resistance_proximity(structure: dict, current_price: float) -> dict:
    """
    How close is price to the nearest resistance / range high?
    Returns a confidence_penalty applied to LONG signals.
    """
    resistances = [r for r in structure.get("key_resistance", []) if r > current_price]
    range_high  = structure.get("range", {}).get("range_high", 0)
    if range_high and range_high > current_price:
        resistances.append(range_high)

    if not resistances:
        return {"near_resistance": False, "confidence_penalty": 0.0, "distance_pct": 999.0}

    nearest   = min(resistances)
    dist_pct  = (nearest - current_price) / current_price * 100

    if dist_pct < 0.2:
        level, penalty = "immediate", 0.25
    elif dist_pct < 0.5:
        level, penalty = "very_close", 0.15
    elif dist_pct < 1.0:
        level, penalty = "close", 0.07
    else:
        level, penalty = "far", 0.0

    return {
        "near_resistance": dist_pct < 1.0,
        "nearest_resistance": round(nearest, 2),
        "distance_pct": round(dist_pct, 3),
        "proximity_level": level,
        "confidence_penalty": penalty,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Exhaustion detection
# ──────────────────────────────────────────────────────────────────────────────

def detect_exhaustion(indicators: dict, volume: dict, structure: dict) -> dict:
    """
    Detects when a directional move is running out of steam:
      Long exhaustion  → RSI overbought + CVD declining + possible divergence
      Short exhaustion → RSI oversold + CVD rising + possible divergence
    Returns confidence_penalty for the exhausted direction.
    """
    rsi       = float(indicators.get("rsi") or 50)
    divergence = indicators.get("divergence", "none")
    trend_15m  = structure.get("trend_15m", "ranging")

    delta      = volume.get("delta_imbalance", {})
    cvd_slope  = float(delta.get("cvd_slope") or 0)
    delta_bias = delta.get("delta_bias", "neutral")

    signals, exhausted, direction, penalty = [], False, None, 0.0

    # ── Long exhaustion ───────────────────────────────────────────────────────
    if rsi > 65:
        score = 0
        if rsi > 72:
            score += 2; signals.append(f"RSI overbought ({rsi:.1f})")
        elif rsi > 65:
            score += 1; signals.append(f"RSI elevated ({rsi:.1f})")

        if cvd_slope < -1.0:
            score += 2; signals.append(f"CVD slope declining ({cvd_slope:.2f})")
        elif cvd_slope < 0:
            score += 1; signals.append(f"CVD slope negative ({cvd_slope:.2f})")

        if divergence == "bearish_divergence":
            score += 2; signals.append("bearish RSI divergence")

        if delta_bias == "bearish" and trend_15m == "bullish":
            score += 1; signals.append("price rising but sellers dominating CVD")

        if score >= 3:
            exhausted  = True
            direction  = "long_exhaustion"
            penalty    = min(0.18, score * 0.03)

    # ── Short exhaustion ──────────────────────────────────────────────────────
    elif rsi < 35:
        score = 0
        if rsi < 28:
            score += 2; signals.append(f"RSI oversold ({rsi:.1f})")
        elif rsi < 35:
            score += 1; signals.append(f"RSI low ({rsi:.1f})")

        if cvd_slope > 1.0:
            score += 2; signals.append(f"CVD slope rising ({cvd_slope:.2f})")

        if divergence == "bullish_divergence":
            score += 2; signals.append("bullish RSI divergence")

        if score >= 3:
            exhausted  = True
            direction  = "short_exhaustion"
            penalty    = min(0.18, score * 0.03)

    return {
        "exhausted":           exhausted,
        "direction":           direction,
        "signals":             signals,
        "confidence_penalty":  penalty,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Breakout validation
# ──────────────────────────────────────────────────────────────────────────────

def validate_breakout(structure: dict, volume: dict) -> dict:
    """
    Before issuing a breakout-based signal, require:
      1. Volume expansion ≥ 1.2x average
      2. No bearish CVD divergence
      3. No heavy sell-side OB imbalance (< −0.25)
    """
    bos = structure.get("bos", {})
    if not bos.get("detected"):
        return {"required": False, "valid": True, "failures": []}

    vol_spike = volume.get("volume_spike", {})
    delta     = volume.get("delta_imbalance", {})
    ob        = volume.get("order_book_imbalance", {})

    failures = []
    vol_ratio    = float(vol_spike.get("ratio") or 0)
    ob_imbalance = float(ob.get("imbalance") or 0)

    if vol_ratio < 1.2:
        failures.append(f"volume {vol_ratio:.1f}x (need ≥1.2x)")
    if delta.get("divergence") == "bearish_divergence":
        failures.append("bearish CVD divergence")
    if delta.get("delta_bias") == "bearish":
        failures.append(f"bearish CVD ({delta.get('delta_pct', 0):.1f}%)")
    if ob_imbalance < -0.25:
        failures.append(f"sell OB imbalance ({ob_imbalance:.2f})")

    return {
        "required":  True,
        "valid":     len(failures) == 0,
        "failures":  failures,
        "direction": bos.get("direction"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Master context resolver
# ──────────────────────────────────────────────────────────────────────────────

def compute_context(
    structure:     dict,
    volume:        dict,
    indicators:    dict,
    current_price: float,
) -> dict:
    """
    Compute full directional context with priority ordering.
    Returns:
      bias              — "bullish" | "bearish" | "neutral"
      htf_bias          — structure-only bias
      order_flow_bias   — order-flow-only bias
      conflicts         — list of detected conflicts
      long_blocks       — reasons that block LONG
      short_blocks      — reasons that block SHORT
      long_penalty      — total score penalty for LONG
      short_penalty     — total score penalty for SHORT
      fake_breakout     — fake breakout analysis
      resistance_prox   — resistance proximity analysis
      exhaustion        — exhaustion analysis
      breakout_valid    — breakout validation result
    """
    trend_4h   = structure.get("trend_4h", "ranging")
    trend_15m  = structure.get("trend_15m", "ranging")

    delta      = volume.get("delta_imbalance", {})
    ob         = volume.get("order_book_imbalance", {})
    whale      = volume.get("whale_activity", {})
    ind_bias   = indicators.get("bias", "neutral")

    # ── Tier 1: Structure (HTF) ───────────────────────────────────────────────
    if trend_4h == "bullish":
        htf_bias = "bullish"
    elif trend_4h == "bearish":
        htf_bias = "bearish"
    else:
        # 4H ranging — use 15m for short-term HTF
        htf_bias = trend_15m if trend_15m in ("bullish", "bearish") else "neutral"

    # ── Tier 2: Order flow ────────────────────────────────────────────────────
    bull_of = sum([
        delta.get("delta_bias") == "bullish",
        ob.get("bias") == "bullish",
        whale.get("behavior") == "accumulation",
    ])
    bear_of = sum([
        delta.get("delta_bias") == "bearish",
        ob.get("bias") == "bearish",
        whale.get("behavior") == "distribution",
    ])
    if bull_of > bear_of:
        of_bias = "bullish"
    elif bear_of > bull_of:
        of_bias = "bearish"
    else:
        of_bias = "neutral"

    # ── Conflict detection ────────────────────────────────────────────────────
    conflicts = []

    if htf_bias != "neutral" and of_bias != "neutral" and htf_bias != of_bias:
        conflicts.append(
            f"Structure ({htf_bias}) conflicts with order flow ({of_bias})"
        )

    if ind_bias != "neutral" and htf_bias != "neutral" and ind_bias != htf_bias:
        conflicts.append(
            f"Indicators ({ind_bias}) overridden by structure ({htf_bias})"
        )

    if ind_bias != "neutral" and of_bias != "neutral" and ind_bias != of_bias:
        conflicts.append(
            f"Indicators ({ind_bias}) overridden by order flow ({of_bias})"
        )

    # ── Derive master bias (structure wins; order flow adjudicates ranging) ───
    if htf_bias != "neutral":
        if of_bias != "neutral" and of_bias != htf_bias:
            # Structure + order flow conflict → cautious neutral
            master_bias = "neutral"
        else:
            master_bias = htf_bias
    elif of_bias != "neutral":
        master_bias = of_bias
    else:
        master_bias = "neutral"

    # ── Sub-analyses ─────────────────────────────────────────────────────────
    fake_bo    = detect_fake_breakout(structure, volume, current_price)
    res_prox   = compute_resistance_proximity(structure, current_price)
    exhaustion = detect_exhaustion(indicators, volume, structure)
    bo_valid   = validate_breakout(structure, volume)

    # ── Aggregate penalties & blocks ─────────────────────────────────────────
    long_blocks  = []
    short_blocks = []
    long_penalty  = 0.0
    short_penalty = 0.0

    # Fake breakout blocks
    if fake_bo.get("detected"):
        if fake_bo.get("blocked_signal") == "LONG":
            long_blocks.append(f"Fake breakout: {fake_bo.get('reason')}")
            long_penalty += 0.20
        elif fake_bo.get("blocked_signal") == "SHORT":
            short_blocks.append("Fake bearish breakout: no order flow confirmation")
            short_penalty += 0.10

    # Invalid breakout blocks
    if not bo_valid.get("valid") and bo_valid.get("required"):
        direction_bo = bo_valid.get("direction", "")
        if direction_bo == "bullish":
            msg = "Breakout unvalidated: " + "; ".join(bo_valid.get("failures", []))
            long_blocks.append(msg)
            long_penalty += 0.12
        elif direction_bo == "bearish":
            short_blocks.append("Bearish breakout unvalidated")
            short_penalty += 0.08

    # Resistance proximity (LONG penalty)
    if res_prox.get("near_resistance"):
        msg = (f"Near resistance ${res_prox['nearest_resistance']:,.0f} "
               f"({res_prox['distance_pct']:.2f}% away — {res_prox['proximity_level']})")
        long_blocks.append(msg)
        long_penalty += res_prox["confidence_penalty"]

    # Exhaustion
    if exhaustion.get("exhausted"):
        if exhaustion["direction"] == "long_exhaustion":
            long_blocks.append("Long exhaustion: " + "; ".join(exhaustion["signals"]))
            long_penalty += exhaustion["confidence_penalty"]
        elif exhaustion["direction"] == "short_exhaustion":
            short_blocks.append("Short exhaustion: " + "; ".join(exhaustion["signals"]))
            short_penalty += exhaustion["confidence_penalty"]

    # HTF structure hard-caps
    if htf_bias == "bearish" and of_bias == "bearish":
        long_blocks.append("HTF bearish + order flow bearish → hard block LONG")
        long_penalty += 0.30
    if htf_bias == "bullish" and of_bias == "bullish":
        short_blocks.append("HTF bullish + order flow bullish → hard block SHORT")
        short_penalty += 0.30

    return {
        "bias":             master_bias,
        "htf_bias":         htf_bias,
        "order_flow_bias":  of_bias,
        "conflicts":        conflicts,
        "long_blocks":      long_blocks,
        "short_blocks":     short_blocks,
        "long_penalty":     round(min(long_penalty,  0.50), 3),
        "short_penalty":    round(min(short_penalty, 0.50), 3),
        "fake_breakout":    fake_bo,
        "resistance_prox":  res_prox,
        "exhaustion":       exhaustion,
        "breakout_valid":   bo_valid,
    }
