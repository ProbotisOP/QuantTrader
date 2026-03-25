"""
Strategy / Decision Agent — Context-Aware Edition
───────────────────────────────────────────────────
Replaces fixed logic with:
  1. Regime-aware confluence scoring
     → Trending:  breakout/continuation setups weighted higher
     → Ranging:   mean-reversion setups weighted higher
  2. Dynamic confidence threshold from adaptive_confidence agent
  3. Entry price from entry_optimizer (not just current price)
  4. Trade quality gate (grade A/B only)
  5. Setup lifecycle awareness (prefer confirming/triggered setups)
"""
import time
import logging
from typing import Optional

from agents.base_agent import BaseAgent
from agents.risk_management import RiskManagementAgent
from agents.context_engine import compute_context
from agents.chart_pattern_engine import analyze_chart
from config import config

logger = logging.getLogger("agent.strategy")


# ──────────────────────────────────────────────────────────────────────────────
# Confluence builder — regime-aware
# ──────────────────────────────────────────────────────────────────────────────

def _build_confluence(
    structure: dict,
    pattern: dict,
    indicators: dict,
    volume: dict,
    sentiment: dict,
    regime: str,
) -> dict:
    long_score = 0.0
    short_score = 0.0
    long_reasons = []
    short_reasons = []
    rejections = []

    is_trending = regime == "trending"
    is_ranging = regime == "ranging"

    # ── STRUCTURE (weight 0.28) ───────────────────────────────────────────
    s_trend_4h = structure.get("trend_4h", "ranging")
    s_trend_15m = structure.get("trend_15m", "ranging")
    s_bos = structure.get("bos", {})

    if s_trend_4h == "bullish":
        w = 0.22 if is_trending else 0.14
        long_score += w
        long_reasons.append("4H trend bullish")
    elif s_trend_4h == "bearish":
        w = 0.22 if is_trending else 0.14
        short_score += w
        short_reasons.append("4H trend bearish")
    else:
        if is_trending:
            rejections.append("4H ranging — contradicts trending regime assumption")
        else:
            rejections.append("4H trend ranging — no directional bias")

    if s_trend_15m == "bullish":
        w = 0.10 if is_trending else 0.06
        long_score += w
        long_reasons.append("15m trend aligned bullish")
    elif s_trend_15m == "bearish":
        w = 0.10 if is_trending else 0.06
        short_score += w
        short_reasons.append("15m trend aligned bearish")

    if s_bos.get("detected"):
        bos_dir = s_bos.get("direction")
        bos_lvl = s_bos.get("level")
        if bos_dir == "bullish":
            long_score += 0.08
            long_reasons.append(f"Break of structure bullish @ {bos_lvl}")
        elif bos_dir == "bearish":
            short_score += 0.08
            short_reasons.append(f"Break of structure bearish @ {bos_lvl}")

    # ── RANGING-SPECIFIC: Mean reversion scoring ──────────────────────────
    if is_ranging:
        rng = structure.get("range", {})
        price = structure.get("current_price_approx")
        if rng.get("in_range"):
            rh = rng.get("range_high", 0)
            rl = rng.get("range_low", 0)
            rng_mid = (rh + rl) / 2 if rh and rl else 0

            # Near range bottom → favor long (mean reversion)
            # Near range top    → favor short (mean reversion)
            if rl and rh:
                # We'll infer proximity from indicator RSI
                rsi = indicators.get("rsi", 50)
                if float(rsi) < 35:
                    long_score += 0.15
                    long_reasons.append(f"Range support zone + RSI oversold ({rsi:.1f}) — mean reversion long")
                elif float(rsi) > 65:
                    short_score += 0.15
                    short_reasons.append(f"Range resistance zone + RSI overbought ({rsi:.1f}) — mean reversion short")

    # ── PATTERN (weight 0.20) ─────────────────────────────────────────────
    breakout = pattern.get("breakout_setup", {})
    vol_squeeze = pattern.get("volatility_squeeze", {})
    pat_quality = float(pattern.get("pattern_quality_score", 0))
    structure_phase = pattern.get("structure_phase", "normal")

    if breakout.get("setup") and breakout.get("direction") == "bullish":
        w = 0.14 * (1 + pat_quality * 0.5)
        long_score += w
        long_reasons.append(f"Bullish breakout setup @ {breakout.get('breakout_level')}")
    elif breakout.get("setup") and breakout.get("direction") == "bearish":
        w = 0.14 * (1 + pat_quality * 0.5)
        short_score += w
        short_reasons.append(f"Bearish breakout setup @ {breakout.get('breakout_level')}")

    if vol_squeeze.get("squeeze"):
        intensity = float(vol_squeeze.get("intensity", 0))
        bonus = 0.06 * (1 + intensity)
        long_score += bonus
        short_score += bonus
        msg = f"Volatility squeeze intensity {intensity:.2f} — breakout imminent"
        long_reasons.append(msg)
        short_reasons.append(msg)

    if structure_phase == "compression":
        long_score += 0.04
        short_score += 0.04
        long_reasons.append("Market in compression phase")
        short_reasons.append("Market in compression phase")

    # ── INDICATORS (weight 0.24) ──────────────────────────────────────────
    ind_bias = indicators.get("bias", "neutral")
    macd_cross = indicators.get("macd_cross", "none")
    divergence = indicators.get("divergence", "none")
    rsi_state = indicators.get("rsi_state", "neutral")
    ema_cross = indicators.get("ema_cross", "none")
    price_above_vwap = indicators.get("price_above_vwap", False)

    if ind_bias == "bullish":
        long_score += 0.12
        long_reasons.append("Indicator bias bullish (RSI/MACD/EMA alignment)")
    elif ind_bias == "bearish":
        short_score += 0.12
        short_reasons.append("Indicator bias bearish (RSI/MACD/EMA alignment)")

    if macd_cross == "bullish":
        long_score += 0.05
        long_reasons.append("MACD bullish crossover")
    elif macd_cross == "bearish":
        short_score += 0.05
        short_reasons.append("MACD bearish crossover")

    if divergence == "bullish_divergence":
        w = 0.07 if is_ranging else 0.04
        long_score += w
        long_reasons.append("RSI bullish divergence")
    elif divergence == "bearish_divergence":
        w = 0.07 if is_ranging else 0.04
        short_score += w
        short_reasons.append("RSI bearish divergence")

    if rsi_state == "oversold":
        w = 0.06 if is_ranging else 0.03
        long_score += w
        long_reasons.append("RSI oversold — potential reversal")
    elif rsi_state == "overbought":
        w = 0.06 if is_ranging else 0.03
        short_score += w
        short_reasons.append("RSI overbought — potential pullback")

    if ema_cross == "golden_cross":
        long_score += 0.04
        long_reasons.append("Golden cross EMA 20/50")
    elif ema_cross == "death_cross":
        short_score += 0.04
        short_reasons.append("Death cross EMA 20/50")

    if price_above_vwap:
        long_score += 0.02
        long_reasons.append("Price above VWAP")
    else:
        short_score += 0.02
        short_reasons.append("Price below VWAP")

    # ── VOLUME & WHALE (weight 0.18) ──────────────────────────────────────
    vol_bias = volume.get("bias", "neutral")
    whale = volume.get("whale_activity", {})
    vol_spike = volume.get("volume_spike", {})
    delta = volume.get("delta_imbalance", {})
    absorption = volume.get("absorption", {})
    spoofing = volume.get("spoofing", {})

    if vol_bias == "bullish":
        long_score += 0.08
        long_reasons.append("Volume/whale bias bullish")
    elif vol_bias == "bearish":
        short_score += 0.08
        short_reasons.append("Volume/whale bias bearish")

    if vol_spike.get("spike"):
        ratio = vol_spike.get("ratio", 0)
        long_score += 0.04
        short_score += 0.04
        long_reasons.append(f"Volume spike {ratio:.1f}x")
        short_reasons.append(f"Volume spike {ratio:.1f}x")

    # Delta imbalance
    delta_bias = delta.get("delta_bias", "neutral")
    if delta_bias == "bullish":
        long_score += 0.05
        long_reasons.append(f"CVD bullish ({delta.get('delta_pct', 0):.1f}% buy pressure)")
    elif delta_bias == "bearish":
        short_score += 0.05
        short_reasons.append(f"CVD bearish ({delta.get('delta_pct', 0):.1f}% sell pressure)")

    # Delta divergence
    delta_div = delta.get("divergence", "none")
    if delta_div == "bullish_divergence":
        long_score += 0.05
        long_reasons.append("CVD bullish divergence (buyers absorbing at lows)")
    elif delta_div == "bearish_divergence":
        short_score += 0.05
        short_reasons.append("CVD bearish divergence (sellers absorbing at highs)")

    # Absorption
    if absorption.get("type") == "bullish_absorption":
        long_score += 0.06
        long_reasons.append(f"Bullish absorption zone @ {absorption.get('level')} ({absorption.get('count')} candles)")
    elif absorption.get("type") == "bearish_absorption":
        short_score += 0.06
        short_reasons.append(f"Bearish absorption zone @ {absorption.get('level')}")

    # Spoofing
    if spoofing.get("detected"):
        spoof_type = spoofing.get("spoof_type")
        if spoof_type == "fake_ask_wall":
            long_score += 0.04
            long_reasons.append("Fake ask wall detected — bullish")
        elif spoof_type == "fake_bid_wall":
            short_score += 0.04
            short_reasons.append("Fake bid wall detected — bearish")
        else:
            rejections.append(f"Mixed spoofing detected — uncertain pressure")

    # ── SENTIMENT (weight 0.10) ───────────────────────────────────────────
    sent = sentiment.get("overall_sentiment", "neutral")
    fg = sentiment.get("fear_greed_index", {}).get("value", 50) if sentiment else 50
    high_impact = sentiment.get("high_impact_event_detected", False)

    if high_impact:
        rejections.append("High-impact event detected — elevated risk")

    if sent == "bullish":
        long_score += 0.05
        long_reasons.append("News sentiment bullish")
    elif sent == "bearish":
        short_score += 0.05
        short_reasons.append("News sentiment bearish")

    if fg < 25 and ind_bias == "bullish":
        long_score += 0.03
        long_reasons.append(f"Extreme fear ({fg}) + bullish indicators = contrarian long")

    # ── NORMALIZE & DECIDE ────────────────────────────────────────────────
    long_score = round(min(long_score, 1.0), 3)
    short_score = round(min(short_score, 1.0), 3)

    if long_score >= short_score:
        return {
            "direction": "LONG",
            "score": long_score,
            "reasons": long_reasons,
            "opposing_score": short_score,
            "rejections": rejections,
        }
    return {
        "direction": "SHORT",
        "score": short_score,
        "reasons": short_reasons,
        "opposing_score": long_score,
        "rejections": rejections,
    }


def _parse_rr(rr_str: str) -> float:
    try:
        return float(str(rr_str).split(":")[1])
    except (IndexError, ValueError, AttributeError):
        return 0.0


def _invalidation_condition(direction: str, structure: dict, current_price: float) -> str:
    if direction == "LONG":
        supports = structure.get("key_support", [])
        level = supports[0] if supports else round(current_price * 0.98, 2)
        return f"Close below structure support at {level}"
    resistances = structure.get("key_resistance", [])
    level = resistances[0] if resistances else round(current_price * 1.02, 2)
    return f"Close above structure resistance at {level}"


class StrategyAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("strategy", run_interval_sec=15)
        self.store = store
        self._risk_agent = RiskManagementAgent(store)
        self._last_signal_ts: float = 0
        self._last_signal_direction: Optional[str] = None
        self._signal_cooldown_sec: int = 300

    async def analyze(self) -> dict:
        outputs = self.store.get_all_agent_outputs()

        structure   = outputs.get("structure", {})
        pattern     = outputs.get("pattern", {})
        indicators  = outputs.get("indicators", {})
        volume      = outputs.get("volume_whale", {})
        sentiment   = outputs.get("sentiment", {})
        adaptive    = outputs.get("adaptive_confidence", {})
        entry_opt   = outputs.get("entry_optimizer", {})
        quality_out = outputs.get("trade_quality", {})
        lifecycle   = outputs.get("setup_lifecycle", {})

        if not structure or not indicators:
            return {"signal": "WAIT", "reason": "Agents initializing", "confidence": 0.0,
                    "directional_bias": "neutral"}

        current_price = self.store.get_price()
        if current_price == 0:
            return {"signal": "WAIT", "reason": "No price data", "confidence": 0.0,
                    "directional_bias": "neutral"}

        # ── Context resolution (priority: structure > order flow > indicators) ──
        ctx              = compute_context(structure, volume, indicators, current_price)
        directional_bias = ctx["bias"]

        # Dynamic threshold
        threshold = adaptive.get("threshold", config.MIN_TRADE_CONFIDENCE)
        regime    = adaptive.get("regime", "mixed")

        # Build raw confluence
        confluence = _build_confluence(
            structure, pattern, indicators, volume, sentiment, regime
        )
        score     = confluence["score"]
        direction = confluence["direction"]
        reasons   = confluence["reasons"]
        rejections = confluence["rejections"]

        # ── Apply context penalties (structure/order-flow override indicators) ──
        if direction == "LONG":
            penalty = ctx["long_penalty"]
            blocks  = ctx["long_blocks"]
        else:
            penalty = ctx["short_penalty"]
            blocks  = ctx["short_blocks"]

        if penalty > 0:
            score = round(max(0.0, score - penalty), 3)
            rejections.extend(blocks)

        for conflict in ctx["conflicts"]:
            rejections.append(f"[CONFLICT] {conflict}")

        # ── Chart pattern engine (geometric analysis layer) ────────────────
        chart_ctx = {}
        try:
            df_15m     = self.store.get_candles("15m")
            chart_out  = analyze_chart(df_15m)
            chart_ctx  = chart_out.get("signal_context", {})
            chart_bias = chart_ctx.get("chart_bias", "neutral")
            score_delta = float(chart_ctx.get("score_delta", 0.0))

            # Apply delta: positive helps the leading direction, negative hurts it
            if direction == "LONG":
                if chart_bias == "bullish":
                    score = round(min(1.0, score + abs(score_delta)), 3)
                    reasons.append(f"Chart structure bullish (delta +{abs(score_delta):.3f})")
                elif chart_bias == "bearish" or score_delta < 0:
                    score = round(max(0.0, score + score_delta), 3)  # score_delta is negative
                    rejections.extend(chart_ctx.get("chart_blocks", []))
            elif direction == "SHORT":
                if chart_bias == "bearish":
                    score = round(min(1.0, score + abs(score_delta)), 3)
                    reasons.append(f"Chart structure bearish (delta +{abs(score_delta):.3f})")
                elif chart_bias == "bullish" or score_delta > 0:
                    score = round(max(0.0, score - abs(score_delta)), 3)
                    rejections.extend(chart_ctx.get("chart_blocks", []))
            else:
                # blocks always applied regardless
                rejections.extend(chart_ctx.get("chart_blocks", []))

        except Exception as _e:
            logger.debug(f"Chart pattern engine skipped: {_e}")

        # ── Lifecycle bonus ───────────────────────────────────────────────
        setup_bonus = 0.0
        for setup in lifecycle.get("setups", []):
            if setup.get("direction") == direction:
                if setup.get("state") == "confirming":
                    setup_bonus = 0.03
                    reasons.append(f"Setup {setup['id']} in confirming state")
                elif setup.get("state") == "triggered":
                    setup_bonus = 0.05
                    reasons.append(f"Setup {setup['id']} triggered (lifecycle confirmation)")
        score = round(min(score + setup_bonus, 1.0), 3)

        # ── Threshold gate ────────────────────────────────────────────────
        if score < threshold:
            return {
                "signal": "WAIT",
                "confidence": score,
                "direction_considered": direction,
                "directional_bias": directional_bias,
                "score": score,
                "threshold_required": threshold,
                "regime": regime,
                "adaptive_factors": adaptive.get("factors", {}),
                "reasons_present": reasons,
                "missing": f"Need {threshold:.0%}, have {score:.0%}",
                "rejections": rejections,
                "context": {
                    "htf_bias":         ctx["htf_bias"],
                    "order_flow_bias":  ctx["order_flow_bias"],
                    "conflicts":        ctx["conflicts"],
                    "blocks":           blocks,
                    "fake_breakout":    ctx["fake_breakout"].get("detected"),
                    "near_resistance":  ctx["resistance_prox"].get("near_resistance"),
                    "exhaustion":       ctx["exhaustion"].get("exhausted"),
                    "chart_bias":       chart_ctx.get("chart_bias", "neutral"),
                    "chart_context":    chart_ctx.get("context_type", "ranging"),
                },
            }

        # ── Cooldown ──────────────────────────────────────────────────────
        now = time.time()
        if (
            direction == self._last_signal_direction
            and (now - self._last_signal_ts) < self._signal_cooldown_sec
        ):
            return {
                "signal": "WAIT",
                "reason": "Cooldown active — same direction signal recently emitted",
                "confidence": score,
                "direction_considered": direction,
                "directional_bias": directional_bias,
            }

        # ── Entry price from optimizer ────────────────────────────────────
        atr        = float(pattern.get("atr") or current_price * 0.005)
        entry_type = entry_opt.get("entry_type", "wait")
        opt_entry  = entry_opt.get("entry_price")

        if opt_entry and entry_type != "wait":
            entry_mid    = float(opt_entry)
            entry_source = f"optimizer_{entry_type}"
        else:
            entry_mid    = current_price
            entry_source = "price_atr_fallback"

        half_atr   = atr * 0.10
        entry_zone = [round(entry_mid - half_atr, 2), round(entry_mid + half_atr, 2)]

        # ── Structure-based SL ────────────────────────────────────────────
        if direction == "LONG":
            supports = structure.get("key_support", [])
            sl = supports[0] if supports else round(entry_mid * 0.98, 2)
        else:
            resistances = structure.get("key_resistance", [])
            sl = resistances[0] if resistances else round(entry_mid * 1.02, 2)

        trade_params = self._risk_agent.get_trade_params(direction.lower(), entry_mid, sl)

        # ── R:R gate ──────────────────────────────────────────────────────
        rr_value = _parse_rr(trade_params.get("risk_reward", "1:0"))
        if rr_value < config.MIN_RR_RATIO:
            return {
                "signal": "WAIT",
                "reason": f"R:R {trade_params.get('risk_reward')} below minimum 1:{config.MIN_RR_RATIO}",
                "confidence": score,
                "direction_considered": direction,
                "directional_bias": directional_bias,
            }

        # ── Trade quality gate ────────────────────────────────────────────
        quality_score = quality_out.get("score", 0.0)
        quality_grade = quality_out.get("grade", "C")
        if quality_out.get("reject", False) or quality_score < config.QUALITY_MIN_GRADE:
            return {
                "signal": "WAIT",
                "reason": f"Trade quality {quality_grade} ({quality_score:.2f}) below minimum",
                "confidence": score,
                "quality_score": quality_score,
                "direction_considered": direction,
                "directional_bias": directional_bias,
                "risk_reward": trade_params.get("risk_reward", "1:0"),
                "entry_zone": entry_zone,
                "stop_loss": trade_params.get("stop_loss"),
            }

        # ── Emit signal ───────────────────────────────────────────────────
        self._last_signal_ts = now
        self._last_signal_direction = direction
        invalidation = _invalidation_condition(direction, structure, current_price)

        # Size adjustment from quality
        base_pos_btc = trade_params["position_size_btc"]
        size_mult = quality_out.get("size_multiplier", 1.0)
        adjusted_pos_btc = round(base_pos_btc * size_mult, 6)
        adjusted_pos_usd = round(adjusted_pos_btc * entry_mid, 2)

        return {
            "signal":            direction,
            "action":            direction,
            "confidence":        score,
            "regime":            regime,
            "directional_bias":  directional_bias,
            "entry_zone":        entry_zone,
            "entry_source":      entry_source,
            "stop_loss":         trade_params["stop_loss"],
            "take_profit":       [trade_params["tp1"], trade_params["tp2"]],
            "risk_reward":       trade_params["risk_reward"],
            "position_size_btc": adjusted_pos_btc,
            "position_size_usd": adjusted_pos_usd,
            "risk_usd":          trade_params["risk_usd"],
            "quality": {
                "score":           quality_score,
                "grade":           quality_grade,
                "breakdown":       quality_out.get("breakdown", {}),
                "size_multiplier": size_mult,
            },
            "context": {
                "htf_bias":         ctx["htf_bias"],
                "order_flow_bias":  ctx["order_flow_bias"],
                "conflicts":        ctx["conflicts"],
                "fake_breakout":    ctx["fake_breakout"],
                "resistance_prox":  ctx["resistance_prox"],
                "exhaustion":       ctx["exhaustion"],
                "breakout_valid":   ctx["breakout_valid"],
            },
            "reasoning":          reasons,
            "rejections":         rejections,
            "invalidated_if":     invalidation,
            "adaptive_threshold": threshold,
            "agent_scores": {
                "structure":       structure.get("confidence", 0),
                "pattern":         pattern.get("pattern_quality_score", 0),
                "indicators":      indicators.get("confidence", 0),
                "volume":          volume.get("confidence", 0),
                "sentiment":       sentiment.get("confidence", 0),
                "entry_precision": entry_opt.get("quality", 0),
            },
        }
