"""
Chart Pattern Detection Engine
───────────────────────────────
True chart-reading: pivots → structure → patterns → strategy context.

Pipeline:
  1. Pivot detection    — swing highs/lows with left/right window confirmation
  2. Structure sequence — HH, HL, LH, LL labeling from pivot series
  3. Pattern detection:
       • Range / Consolidation   (equal highs + equal lows)
       • Compression / Triangle  (lower highs + higher lows)
       • Breakout                (close beyond structure level + volume)
       • Fake Breakout           (break + same-session rejection)
       • Trend Channel           (regression lines through pivot highs/lows)
  4. S/R zone clustering  — group nearby pivot prices by proximity
  5. Confidence scoring   — each pattern gets strength + reliability
  6. Signal context       — chart_bias, blocks, score_delta for strategy

All geometry is returned in {ts: unix_seconds, value: price} format
so the frontend can draw it directly on lightweight-charts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
import pandas as pd


# ─── Types ───────────────────────────────────────────────────────────────────

SwingKind = Literal["high", "low"]


@dataclass
class SwingPoint:
    bar:   int
    price: float
    kind:  SwingKind
    ts:    int       # unix seconds


# ─── 1. Pivot Detection ───────────────────────────────────────────────────────

def detect_pivots(df: pd.DataFrame, left: int = 3, right: int = 3) -> list[SwingPoint]:
    """
    Swing highs: high[i] strictly greater than all highs in [i-left .. i-1] and [i+1 .. i+right]
    Swing lows:  low[i]  strictly less    than all lows  in [i-left .. i-1] and [i+1 .. i+right]

    Uses the actual OHLC wicks (high/low), not just close prices.
    """
    n = len(df)
    highs = df["high"].values.astype(float)
    lows  = df["low"].values.astype(float)
    ts    = _timestamps(df)

    pivots: list[SwingPoint] = []
    for i in range(left, n - right):
        # Swing high
        if (all(highs[i] > highs[i - j] for j in range(1, left + 1)) and
                all(highs[i] > highs[i + j] for j in range(1, right + 1))):
            pivots.append(SwingPoint(bar=i, price=float(highs[i]), kind="high", ts=ts[i]))

        # Swing low
        if (all(lows[i] < lows[i - j] for j in range(1, left + 1)) and
                all(lows[i] < lows[i + j] for j in range(1, right + 1))):
            pivots.append(SwingPoint(bar=i, price=float(lows[i]), kind="low", ts=ts[i]))

    pivots.sort(key=lambda p: p.bar)

    # Deduplicate: if a pivot of the same kind appears within 2 bars, keep the more extreme one
    deduped: list[SwingPoint] = []
    for p in pivots:
        if (deduped and deduped[-1].kind == p.kind and
                abs(p.bar - deduped[-1].bar) <= 2):
            # Keep the more extreme pivot
            if (p.kind == "high" and p.price > deduped[-1].price) or \
               (p.kind == "low"  and p.price < deduped[-1].price):
                deduped[-1] = p
        else:
            deduped.append(p)

    return deduped


# ─── 2. Structure Sequence ────────────────────────────────────────────────────

def build_structure(pivots: list[SwingPoint]) -> dict:
    """
    Label each swing point as HH / HL / LH / LL by comparing it to the
    previous pivot of the same kind.  Then classify the overall trend from
    the most recent 6 labels.

    Returns:
      trend              — "bullish" | "bearish" | "ranging"
      sequence           — last 8 labels (strings)
      sequence_detail    — last 8 labels with price/bar/ts
      last_swing_high    — price of most recent swing high
      last_swing_low     — price of most recent swing low
      last_hh / last_hl / last_lh / last_ll — most recent price for each label
    """
    swing_highs = [p for p in pivots if p.kind == "high"]
    swing_lows  = [p for p in pivots if p.kind == "low"]

    labeled: list[tuple[str, SwingPoint]] = []

    for i in range(1, len(swing_highs)):
        label = "HH" if swing_highs[i].price > swing_highs[i - 1].price else "LH"
        labeled.append((label, swing_highs[i]))

    for i in range(1, len(swing_lows)):
        label = "HL" if swing_lows[i].price > swing_lows[i - 1].price else "LL"
        labeled.append((label, swing_lows[i]))

    labeled.sort(key=lambda x: x[1].bar)

    last_n = [lbl for lbl, _ in labeled[-6:]]
    hh_hl  = last_n.count("HH") + last_n.count("HL")
    lh_ll  = last_n.count("LH") + last_n.count("LL")

    if hh_hl >= 4 and hh_hl > lh_ll:
        trend = "bullish"
    elif lh_ll >= 4 and lh_ll > hh_hl:
        trend = "bearish"
    else:
        trend = "ranging"

    def _last(label: str) -> Optional[float]:
        return next((p.price for lbl, p in reversed(labeled) if lbl == label), None)

    return {
        "trend":          trend,
        "sequence":       [lbl for lbl, _ in labeled[-8:]],
        "sequence_detail": [
            {"label": lbl, "price": round(p.price, 2), "bar": p.bar, "ts": p.ts}
            for lbl, p in labeled[-8:]
        ],
        "last_swing_high": swing_highs[-1].price if swing_highs else None,
        "last_swing_low":  swing_lows[-1].price  if swing_lows  else None,
        "last_hh": _last("HH"),
        "last_hl": _last("HL"),
        "last_lh": _last("LH"),
        "last_ll": _last("LL"),
    }


# ─── 3A. Range / Consolidation ────────────────────────────────────────────────

def detect_range(pivots: list[SwingPoint], threshold_pct: float = 0.004) -> dict:
    """
    Range detected when ≥2 swing highs cluster within threshold AND
    ≥2 swing lows cluster within threshold.

    Strength increases with:
      - more touches
      - flatter tops/bottoms (lower spread)
    """
    recent = pivots[-24:] if len(pivots) > 24 else pivots
    sh = [p for p in recent if p.kind == "high"][-5:]
    sl = [p for p in recent if p.kind == "low"][-5:]

    if len(sh) < 2 or len(sl) < 2:
        return {"detected": False}

    high_prices = [p.price for p in sh]
    low_prices  = [p.price for p in sl]

    high_spread = (max(high_prices) - min(high_prices)) / max(high_prices)
    low_spread  = (max(low_prices)  - min(low_prices))  / max(low_prices)

    if high_spread > threshold_pct or low_spread > threshold_pct:
        return {"detected": False}

    range_high = round(max(high_prices), 2)
    range_low  = round(min(low_prices),  2)
    range_pct  = (range_high - range_low) / range_low * 100

    touches   = len(sh) + len(sl)
    flatness  = 1.0 - (high_spread + low_spread) / (2 * threshold_pct)
    strength  = round(min(1.0, (touches / 8) * 0.5 + flatness * 0.5), 3)

    all_recent = sh + sl
    return {
        "detected":     True,
        "range_high":   range_high,
        "range_low":    range_low,
        "range_pct":    round(range_pct, 3),
        "touches_high": len(sh),
        "touches_low":  len(sl),
        "strength":     strength,
        "reliability":  round(min(0.9, 0.5 + touches * 0.08), 3),
        "ts_start":     min(p.ts for p in all_recent),
        "ts_end":       max(p.ts for p in all_recent),
    }


# ─── 3B. Compression / Triangle ───────────────────────────────────────────────

def detect_compression(pivots: list[SwingPoint]) -> dict:
    """
    Symmetrical triangle: strictly lower highs + strictly higher lows.
    Requires ≥3 of each type within the recent pivot window.

    Returns boundary lines for visual rendering.
    """
    recent = pivots[-20:] if len(pivots) > 20 else pivots
    sh = [p for p in recent if p.kind == "high"][-4:]
    sl = [p for p in recent if p.kind == "low"][-4:]

    if len(sh) < 3 or len(sl) < 3:
        return {"detected": False}

    lower_highs = all(sh[i].price < sh[i - 1].price for i in range(1, len(sh)))
    higher_lows = all(sl[i].price > sl[i - 1].price for i in range(1, len(sl)))

    if not (lower_highs and higher_lows):
        return {"detected": False}

    initial_range = sh[0].price - sl[0].price
    current_range = sh[-1].price - sl[-1].price
    if initial_range <= 0:
        return {"detected": False}

    compression_pct = (initial_range - current_range) / initial_range
    apex_price      = round((sh[-1].price + sl[-1].price) / 2, 2)
    strength        = round(min(1.0, compression_pct * 1.8), 3)

    return {
        "detected":         True,
        "type":             "symmetrical_triangle",
        "upper_bound":      round(sh[-1].price, 2),
        "lower_bound":      round(sl[-1].price, 2),
        "apex_price":       apex_price,
        "compression_pct":  round(compression_pct * 100, 2),
        "strength":         strength,
        "reliability":      0.78,
        "ts_start":         min(sh[0].ts, sl[0].ts),
        "ts_end":           max(sh[-1].ts, sl[-1].ts),
        "upper_line": [
            {"ts": sh[0].ts, "value": round(sh[0].price, 2)},
            {"ts": sh[-1].ts, "value": round(sh[-1].price, 2)},
        ],
        "lower_line": [
            {"ts": sl[0].ts, "value": round(sl[0].price, 2)},
            {"ts": sl[-1].ts, "value": round(sl[-1].price, 2)},
        ],
    }


# ─── 3C. Breakout ─────────────────────────────────────────────────────────────

def detect_breakout(df: pd.DataFrame, pivots: list[SwingPoint],
                    structure: dict) -> dict:
    """
    Breakout: current close is beyond the last confirmed swing high/low.

    Volume confirmation: last bar volume > 1.3× 20-bar average.
    Strength scales with distance moved beyond the level.
    """
    if not pivots or len(df) < 5:
        return {"detected": False}

    last_close = float(df["close"].iloc[-1])
    last_sh    = structure.get("last_swing_high")
    last_sl    = structure.get("last_swing_low")

    vol_confirm = False
    if len(df) >= 21:
        avg_vol  = float(df["volume"].iloc[-21:-1].mean())
        last_vol = float(df["volume"].iloc[-1])
        vol_confirm = last_vol > avg_vol * 1.3

    if last_sh and last_close > last_sh:
        move_pct = (last_close - last_sh) / last_sh * 100
        return {
            "detected":         True,
            "direction":        "bullish",
            "level":            round(last_sh, 2),
            "move_pct":         round(move_pct, 3),
            "volume_confirmed": vol_confirm,
            "strength":         round(min(1.0, move_pct / 0.6), 3),
            "reliability":      0.85 if vol_confirm else 0.55,
        }

    if last_sl and last_close < last_sl:
        move_pct = (last_sl - last_close) / last_sl * 100
        return {
            "detected":         True,
            "direction":        "bearish",
            "level":            round(last_sl, 2),
            "move_pct":         round(move_pct, 3),
            "volume_confirmed": vol_confirm,
            "strength":         round(min(1.0, move_pct / 0.6), 3),
            "reliability":      0.85 if vol_confirm else 0.55,
        }

    return {"detected": False}


# ─── 3D. Fake Breakout ────────────────────────────────────────────────────────

def detect_fake_breakout_chart(df: pd.DataFrame,
                               pivots: list[SwingPoint]) -> dict:
    """
    Checks the last 6 closed bars:
      If any bar closed above the last swing high but current close is back below → bullish fake BO.
      If any bar closed below the last swing low  but current close is back above → bearish fake BO.

    Rejection strength scales with how far price snapped back.
    """
    if len(df) < 7 or not pivots:
        return {"detected": False}

    sh = [p for p in pivots if p.kind == "high"]
    sl = [p for p in pivots if p.kind == "low"]
    if not sh or not sl:
        return {"detected": False}

    last_sh_price = sh[-1].price
    last_sl_price = sl[-1].price

    # Look at bars [-7 .. -2] (exclude the most recent in-progress bar)
    window_closes = df["close"].iloc[-7:-1].values.astype(float)
    current_close = float(df["close"].iloc[-1])

    # Bullish fake — someone broke above, then fell back
    if any(c > last_sh_price for c in window_closes) and current_close < last_sh_price:
        max_above      = float(max(c for c in window_closes if c > last_sh_price))
        rejection_pct  = (max_above - current_close) / last_sh_price * 100
        return {
            "detected":       True,
            "direction":      "bullish_failed",
            "level":          round(last_sh_price, 2),
            "max_above":      round(max_above, 2),
            "rejection_pct":  round(rejection_pct, 3),
            "strength":       round(min(1.0, rejection_pct / 0.5), 3),
            "reliability":    0.72,
        }

    # Bearish fake — someone broke below, then recovered
    if any(c < last_sl_price for c in window_closes) and current_close > last_sl_price:
        min_below      = float(min(c for c in window_closes if c < last_sl_price))
        rejection_pct  = (current_close - min_below) / last_sl_price * 100
        return {
            "detected":       True,
            "direction":      "bearish_failed",
            "level":          round(last_sl_price, 2),
            "min_below":      round(min_below, 2),
            "rejection_pct":  round(rejection_pct, 3),
            "strength":       round(min(1.0, rejection_pct / 0.5), 3),
            "reliability":    0.72,
        }

    return {"detected": False}


# ─── 3E. Trend Channel ────────────────────────────────────────────────────────

def detect_channel(df: pd.DataFrame, pivots: list[SwingPoint]) -> dict:
    """
    Fit separate linear regressions through the last 5 swing highs and
    last 5 swing lows.  Channel is valid when:
      - R² of both fits ≥ 0.70
      - slope difference between the two lines < 0.05% of price (parallel)

    Returns upper/lower line as 2-point segments for the frontend.
    """
    sh = [p for p in pivots if p.kind == "high"][-5:]
    sl = [p for p in pivots if p.kind == "low"][-5:]

    if len(sh) < 3 or len(sl) < 3:
        return {"detected": False}

    ts_arr   = _timestamps(df)
    n        = len(df)
    price_lvl = float(df["close"].iloc[-1])

    def _fit(points: list[SwingPoint]):
        x = np.array([p.bar for p in points], dtype=float)
        y = np.array([p.price for p in points], dtype=float)
        coef = np.polyfit(x, y, 1)
        pred = np.polyval(coef, x)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        return coef, max(0.0, r2)

    h_coef, h_r2 = _fit(sh)
    l_coef, l_r2 = _fit(sl)

    r2_avg = (h_r2 + l_r2) / 2
    if r2_avg < 0.70:
        return {"detected": False}

    slope_diff_pct = abs(h_coef[0] - l_coef[0]) / price_lvl * 100
    if slope_diff_pct > 0.05:
        return {"detected": False}

    avg_slope = (h_coef[0] + l_coef[0]) / 2
    slope_pct = avg_slope / price_lvl * 100

    channel_type = (
        "ascending"  if slope_pct >  0.005 else
        "descending" if slope_pct < -0.005 else
        "horizontal"
    )

    first_bar = min(sh[0].bar, sl[0].bar)
    last_bar  = min(max(sh[-1].bar, sl[-1].bar), n - 1)

    upper_line = [
        {"ts": int(ts_arr[first_bar]), "value": round(float(np.polyval(h_coef, first_bar)), 2)},
        {"ts": int(ts_arr[last_bar]),  "value": round(float(np.polyval(h_coef, last_bar)),  2)},
    ]
    lower_line = [
        {"ts": int(ts_arr[first_bar]), "value": round(float(np.polyval(l_coef, first_bar)), 2)},
        {"ts": int(ts_arr[last_bar]),  "value": round(float(np.polyval(l_coef, last_bar)),  2)},
    ]

    upper_now = round(float(np.polyval(h_coef, n - 1)), 2)
    lower_now = round(float(np.polyval(l_coef, n - 1)), 2)

    return {
        "detected":    True,
        "type":        channel_type,
        "upper_now":   upper_now,
        "lower_now":   lower_now,
        "slope_pct":   round(slope_pct, 5),
        "r_squared":   round(r2_avg, 3),
        "strength":    round(min(1.0, r2_avg), 3),
        "reliability": round(r2_avg, 3),
        "upper_line":  upper_line,
        "lower_line":  lower_line,
    }


# ─── 4. S/R Zone Clustering ───────────────────────────────────────────────────

def cluster_sr_zones(pivots: list[SwingPoint],
                     threshold_pct: float = 0.003) -> list[dict]:
    """
    Group pivot prices that are within threshold_pct of each other into zones.
    Zones with more touches are stronger.
    Kind is determined by the majority (high → resistance, low → support).
    """
    if not pivots:
        return []

    pool = list(pivots[-50:])  # use last 50 pivots
    used = [False] * len(pool)
    zones = []

    for i, anchor in enumerate(pool):
        if used[i]:
            continue
        cluster = [anchor]
        used[i] = True

        for j in range(i + 1, len(pool)):
            if used[j]:
                continue
            if abs(pool[j].price - anchor.price) / anchor.price <= threshold_pct:
                cluster.append(pool[j])
                used[j] = True

        prices   = [p.price for p in cluster]
        tss      = [p.ts    for p in cluster]
        n_high   = sum(1 for p in cluster if p.kind == "high")
        n_low    = sum(1 for p in cluster if p.kind == "low")
        kind     = "resistance" if n_high >= n_low else "support"
        touches  = len(cluster)
        strength = round(min(1.0, touches / 5), 3)

        zones.append({
            "price":    round(float(np.mean(prices)), 2),
            "high":     round(max(prices), 2),
            "low":      round(min(prices), 2),
            "kind":     kind,
            "touches":  touches,
            "strength": strength,
            "ts_first": min(tss),
            "ts_last":  max(tss),
        })

    # Sort descending by price
    zones.sort(key=lambda z: z["price"], reverse=True)
    return zones


# ─── 5. Confidence Scoring ────────────────────────────────────────────────────

def _score_patterns(patterns: list[dict]) -> float:
    """
    Combined quality score across all detected patterns.
    Stronger + more reliable patterns contribute more.
    """
    if not patterns:
        return 0.0
    scores = [p["strength"] * p.get("reliability", 0.6) for p in patterns]
    return round(min(1.0, max(scores) * 0.6 + sum(scores) / len(scores) * 0.4), 3)


# ─── 6. Signal Context for Strategy ─────────────────────────────────────────

def _signal_context(
    structure: dict,
    patterns:  list[dict],
    breakout:  dict,
    fake_bo:   dict,
    sr_zones:  list[dict],
    current_price: float,
) -> dict:
    """
    Translate chart analysis into strategy-usable fields:
      chart_bias    — "bullish" | "bearish" | "neutral"
      chart_blocks  — list of block strings
      score_delta   — float to add/subtract from confluence score
      context_type  — "trending" | "ranging" | "reversal"
    """
    chart_bias   = "neutral"
    chart_blocks: list[str] = []
    score_delta  = 0.0
    context_type = "ranging"

    trend = structure.get("trend", "ranging")
    seq   = structure.get("sequence", [])

    # ── Trend bias ────────────────────────────────────────────────────────
    if trend == "bullish":
        chart_bias   = "bullish"
        score_delta  += 0.07
        context_type  = "trending"
    elif trend == "bearish":
        chart_bias   = "bearish"
        score_delta  -= 0.07   # penalty on LONG, bonus on SHORT applied in strategy
        context_type  = "trending"

    # ── Breakout confirmation ─────────────────────────────────────────────
    if breakout.get("detected"):
        bo_dir = breakout["direction"]
        vol_ok = breakout.get("volume_confirmed", False)
        delta  = 0.12 if vol_ok else 0.05
        if bo_dir == "bullish":
            score_delta  += delta
            chart_bias    = "bullish"
            context_type  = "trending"
        elif bo_dir == "bearish":
            score_delta  -= delta
            chart_bias    = "bearish"
            context_type  = "trending"

    # ── Fake breakout — override bias ─────────────────────────────────────
    if fake_bo.get("detected"):
        fo_dir = fake_bo.get("direction", "")
        lvl    = fake_bo.get("level", 0)
        if fo_dir == "bullish_failed":
            chart_blocks.append(
                f"Chart fake breakout: bullish BOS at {lvl:,.0f} rejected "
                f"({fake_bo['rejection_pct']:.2f}%)"
            )
            score_delta  -= 0.10
            if chart_bias == "bullish":
                chart_bias = "neutral"
            context_type = "reversal"
        elif fo_dir == "bearish_failed":
            chart_blocks.append(
                f"Chart fake breakdown: bearish BOS at {lvl:,.0f} rejected "
                f"({fake_bo['rejection_pct']:.2f}%)"
            )
            score_delta  += 0.08
            context_type = "reversal"

    # ── Compression → imminent move, but no bias ──────────────────────────
    comp = next((p for p in patterns if p["type"] == "compression"), None)
    if comp:
        context_type = "ranging"
        # No bias; adds to both — handled in strategy via pattern_quality_score

    # ── S/R proximity check ───────────────────────────────────────────────
    resistances = [z for z in sr_zones
                   if z["kind"] == "resistance" and z["price"] > current_price]
    if resistances:
        nearest = min(resistances, key=lambda z: z["price"])
        dist_pct = (nearest["price"] - current_price) / current_price * 100
        if dist_pct < 0.4 and nearest["touches"] >= 2:
            chart_blocks.append(
                f"S/R zone at {nearest['price']:,.0f} "
                f"({nearest['touches']} touches, {dist_pct:.2f}% away)"
            )
            score_delta -= 0.06

    return {
        "chart_bias":    chart_bias,
        "chart_blocks":  chart_blocks,
        "score_delta":   round(max(-0.30, min(0.30, score_delta)), 3),
        "context_type":  context_type,
    }


# ─── Master function ─────────────────────────────────────────────────────────

def analyze_chart(df: pd.DataFrame,
                  pivot_left:  int = 3,
                  pivot_right: int = 3) -> dict:
    """
    Full chart analysis pipeline.

    Returns a dict consumed by:
      - /api/chart-analysis/{tf}  (frontend drawing)
      - StrategyAgent             (score_delta + chart_blocks)
    """
    if df is None or df.empty or len(df) < 20:
        return {
            "error":          "insufficient data",
            "pivots":         [],
            "structure":      {"trend": "ranging", "sequence": []},
            "patterns":       [],
            "sr_zones":       [],
            "signal_context": {"chart_bias": "neutral", "chart_blocks": [],
                               "score_delta": 0.0, "context_type": "ranging"},
            "pattern_score":  0.0,
        }

    current_price = float(df["close"].iloc[-1])
    ts_arr        = _timestamps(df)

    # 1. Pivots
    pivots = detect_pivots(df, left=pivot_left, right=pivot_right)

    # 2. Structure
    structure = build_structure(pivots)

    # 3. Patterns
    range_p   = detect_range(pivots)
    comp_p    = detect_compression(pivots)
    bo_p      = detect_breakout(df, pivots, structure)
    fake_bo_p = detect_fake_breakout_chart(df, pivots)
    chan_p    = detect_channel(df, pivots)

    # 4. S/R zones
    sr_zones = cluster_sr_zones(pivots)

    # 5. Build pattern list
    patterns: list[dict] = []

    if range_p.get("detected"):
        patterns.append({
            "type":        "range",
            "label":       f"Range {range_p['range_low']:,.0f}–{range_p['range_high']:,.0f}",
            "strength":    range_p["strength"],
            "reliability": range_p["reliability"],
            "context":     "range",
            "geometry": {
                "box": {
                    "ts_start": range_p["ts_start"],
                    "ts_end":   range_p["ts_end"],
                    "high":     range_p["range_high"],
                    "low":      range_p["range_low"],
                }
            },
        })

    if comp_p.get("detected"):
        patterns.append({
            "type":        "compression",
            "label":       f"Triangle → apex {comp_p['apex_price']:,.0f}",
            "strength":    comp_p["strength"],
            "reliability": comp_p["reliability"],
            "context":     "range",
            "geometry": {
                "upper_line": comp_p["upper_line"],
                "lower_line": comp_p["lower_line"],
                "apex":       comp_p["apex_price"],
                "ts_start":   comp_p["ts_start"],
                "ts_end":     comp_p["ts_end"],
            },
        })

    if bo_p.get("detected"):
        direction = bo_p["direction"]
        vol_tag   = "vol ✓" if bo_p["volume_confirmed"] else "vol ✗"
        patterns.append({
            "type":        "breakout",
            "label":       f"Breakout {'↑' if direction=='bullish' else '↓'} {bo_p['level']:,.0f} ({vol_tag})",
            "direction":   direction,
            "strength":    bo_p["strength"],
            "reliability": bo_p["reliability"],
            "context":     "trend",
            "geometry": {
                "level":     bo_p["level"],
                "direction": direction,
            },
        })

    if fake_bo_p.get("detected"):
        patterns.append({
            "type":        "fake_breakout",
            "label":       f"Fake BO {fake_bo_p['level']:,.0f} → rejected {fake_bo_p['rejection_pct']:.2f}%",
            "direction":   fake_bo_p["direction"],
            "strength":    fake_bo_p["strength"],
            "reliability": fake_bo_p["reliability"],
            "context":     "reversal",
            "geometry": {
                "level":     fake_bo_p["level"],
                "direction": fake_bo_p["direction"],
            },
        })

    if chan_p.get("detected"):
        patterns.append({
            "type":        "channel",
            "label":       f"{chan_p['type'].title()} Channel (R²={chan_p['r_squared']:.2f})",
            "strength":    chan_p["strength"],
            "reliability": chan_p["reliability"],
            "context":     "trend",
            "geometry": {
                "upper_line": chan_p["upper_line"],
                "lower_line": chan_p["lower_line"],
                "upper_now":  chan_p["upper_now"],
                "lower_now":  chan_p["lower_now"],
                "slope_pct":  chan_p["slope_pct"],
            },
        })

    # 6. Signal context
    signal_ctx = _signal_context(
        structure, patterns, bo_p, fake_bo_p, sr_zones, current_price
    )

    # 7. Overall pattern quality score
    pattern_score = _score_patterns(patterns)

    # 8. Pivot output (last 40 pivots, with timing)
    pivot_out = [
        {"bar": p.bar, "price": round(p.price, 2), "kind": p.kind, "ts": p.ts}
        for p in pivots[-40:]
    ]

    return {
        "current_price":  current_price,
        "pivots":         pivot_out,
        "structure":      structure,
        "patterns":       patterns,
        "sr_zones":       sr_zones[:12],
        "signal_context": signal_ctx,
        "pattern_score":  pattern_score,
    }


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _timestamps(df: pd.DataFrame) -> list[int]:
    return [int(pd.Timestamp(t).timestamp()) for t in df.index]
