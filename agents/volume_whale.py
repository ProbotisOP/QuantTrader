"""
Volume & Whale Agent — Advanced Edition
─────────────────────────────────────────
Detects:
  - Volume spikes vs rolling average
  - Liquidity zones (volume profile)
  - Whale accumulation / distribution
  - Delta imbalance (CVD — Cumulative Volume Delta)
  - Absorption zones (price held at level with high volume)
  - Order book spoofing (large orders appearing then vanishing)
"""
import time

import numpy as np
import pandas as pd

from agents.base_agent import BaseAgent
from config import config


# ──────────────────────────────────────────────────────────────────────────────
# Volume spike
# ──────────────────────────────────────────────────────────────────────────────

def _volume_spike(df: pd.DataFrame, lookback: int = 20, multiplier: float = 1.8) -> dict:
    if len(df) < lookback + 2:
        return {"spike": False, "ratio": 0.0}
    avg = df["volume"].iloc[-(lookback + 1):-1].mean()
    current = float(df["volume"].iloc[-1])
    ratio = current / avg if avg > 0 else 0.0
    return {
        "spike": ratio >= multiplier,
        "ratio": round(ratio, 3),
        "current_volume": round(current, 4),
        "avg_volume": round(float(avg), 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Volume Profile / Liquidity zones
# ──────────────────────────────────────────────────────────────────────────────

def _liquidity_zones(df: pd.DataFrame, bins: int = 30) -> list:
    if len(df) < 10:
        return []
    price_min = df["low"].min()
    price_max = df["high"].max()
    if price_max == price_min:
        return []
    edges = np.linspace(price_min, price_max, bins + 1)
    vol_per_bin = np.zeros(bins)
    for _, row in df.iterrows():
        for i in range(bins):
            overlap = max(0, min(row["high"], edges[i + 1]) - max(row["low"], edges[i]))
            candle_range = row["high"] - row["low"]
            if candle_range > 0:
                vol_per_bin[i] += row["volume"] * (overlap / candle_range)
    top_bins = np.argsort(vol_per_bin)[-3:][::-1]
    return [
        {
            "level": round(float((edges[b] + edges[b + 1]) / 2), 2),
            "low": round(float(edges[b]), 2),
            "high": round(float(edges[b + 1]), 2),
            "volume": round(float(vol_per_bin[b]), 4),
        }
        for b in top_bins
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Whale activity
# ──────────────────────────────────────────────────────────────────────────────

def _analyze_whale_activity(whale_trades: list, window_sec: int = 300) -> dict:
    now_ms = int(time.time() * 1000)
    cutoff_ms = now_ms - (window_sec * 1000)
    recent = [t for t in whale_trades if t.timestamp >= cutoff_ms]
    if not recent:
        return {
            "whale_activity": False,
            "buy_volume_usd": 0.0,
            "sell_volume_usd": 0.0,
            "behavior": "none",
            "count": 0,
        }
    buy_vol = sum(t.price * t.qty for t in recent if not t.is_buyer_maker)
    sell_vol = sum(t.price * t.qty for t in recent if t.is_buyer_maker)
    total = buy_vol + sell_vol
    if total == 0:
        behavior = "none"
    elif buy_vol / total > 0.65:
        behavior = "accumulation"
    elif sell_vol / total > 0.65:
        behavior = "distribution"
    else:
        behavior = "mixed"
    return {
        "whale_activity": len(recent) > 0,
        "buy_volume_usd": round(buy_vol, 0),
        "sell_volume_usd": round(sell_vol, 0),
        "total_usd": round(total, 0),
        "buy_pct": round(buy_vol / total * 100, 1) if total else 0,
        "behavior": behavior,
        "count": len(recent),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Delta imbalance (CVD)
# ──────────────────────────────────────────────────────────────────────────────

def _compute_delta_imbalance(delta_history: list, window_points: int = 5) -> dict:
    """
    Compute rolling CVD from stored delta points.
    Positive net_delta → buyer aggression dominates.
    Negative          → seller aggression dominates.

    Also detects price/delta divergence:
      price rising + delta falling = bearish divergence (sellers absorbing)
      price falling + delta rising = bullish divergence (buyers absorbing)
    """
    if not delta_history:
        return {
            "net_delta_btc": 0.0,
            "delta_bias": "neutral",
            "delta_pct": 0.0,
            "divergence": "none",
            "cvd_slope": 0.0,
        }

    recent = delta_history[-window_points:]
    total_buy = sum(p.buy_vol for p in recent)
    total_sell = sum(p.sell_vol for p in recent)
    total = total_buy + total_sell

    net_delta = total_buy - total_sell
    delta_pct = net_delta / total if total > 0 else 0.0

    if delta_pct > 0.10:
        delta_bias = "bullish"
    elif delta_pct < -0.10:
        delta_bias = "bearish"
    else:
        delta_bias = "neutral"

    # CVD slope over all retained points
    cvd_slope = 0.0
    if len(delta_history) >= 3:
        cumulative = []
        running = 0.0
        for p in delta_history[-10:]:
            running += p.buy_vol - p.sell_vol
            cumulative.append(running)
        if len(cumulative) >= 2:
            x = np.arange(len(cumulative), dtype=float)
            coef = np.polyfit(x, cumulative, 1)
            cvd_slope = round(float(coef[0]), 4)

    # Divergence: compare price direction vs delta direction
    divergence = "none"
    if len(recent) >= 2:
        price_start = recent[0].price
        price_end = recent[-1].price
        price_up = price_end > price_start * 1.001

        # Delta slope sign
        delta_positive = net_delta > 0

        if price_up and not delta_positive:
            divergence = "bearish_divergence"  # price up, sellers aggressive
        elif not price_up and delta_positive:
            divergence = "bullish_divergence"  # price down, buyers aggressive

    return {
        "net_delta_btc": round(float(net_delta), 4),
        "delta_bias": delta_bias,
        "delta_pct": round(float(delta_pct * 100), 2),
        "divergence": divergence,
        "cvd_slope": cvd_slope,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Absorption zones
# ──────────────────────────────────────────────────────────────────────────────

def _detect_absorption(df: pd.DataFrame, lookback: int = 20) -> dict:
    """
    Absorption: price repeatedly tests a level with heavy volume
    but candle BODIES don't close beyond it.

    Bullish absorption: repeated attempts to break support with wicks
    but bodies stay above → buyers absorbing sell pressure.

    Bearish absorption: repeated attempts to break resistance with wicks
    but bodies stay below → sellers absorbing buy pressure.
    """
    if len(df) < lookback:
        return {"detected": False, "type": None, "level": None}

    recent = df.iloc[-lookback:]
    avg_vol = recent["volume"].mean()

    # Find candles with high volume and long wicks below (testing support)
    high_vol = recent["volume"] > avg_vol * 1.3

    # Long lower wick = close > open and close > low + (high-low)*0.3
    lower_wick_pct = (recent["close"] - recent["low"]) / (recent["high"] - recent["low"] + 1e-9)
    upper_wick_pct = (recent["high"] - recent["close"]) / (recent["high"] - recent["low"] + 1e-9)

    bullish_absorb_candles = high_vol & (lower_wick_pct > 0.55)  # long lower wick
    bearish_absorb_candles = high_vol & (upper_wick_pct > 0.55)  # long upper wick

    bullish_count = int(bullish_absorb_candles.sum())
    bearish_count = int(bearish_absorb_candles.sum())

    # Need ≥ 3 absorption candles clustered near same price level
    if bullish_count >= 3:
        absorb_lows = recent.loc[bullish_absorb_candles, "low"]
        level_range = absorb_lows.max() - absorb_lows.min()
        price = float(recent["close"].iloc[-1])
        clustered = level_range / price < 0.005  # within 0.5% band
        if clustered:
            return {
                "detected": True,
                "type": "bullish_absorption",
                "level": round(float(absorb_lows.mean()), 2),
                "count": bullish_count,
                "interpretation": "buyers absorbing sell pressure at support",
            }

    if bearish_count >= 3:
        absorb_highs = recent.loc[bearish_absorb_candles, "high"]
        level_range = absorb_highs.max() - absorb_highs.min()
        price = float(recent["close"].iloc[-1])
        clustered = level_range / price < 0.005
        if clustered:
            return {
                "detected": True,
                "type": "bearish_absorption",
                "level": round(float(absorb_highs.mean()), 2),
                "count": bearish_count,
                "interpretation": "sellers absorbing buy pressure at resistance",
            }

    return {"detected": False, "type": None, "level": None}


# ──────────────────────────────────────────────────────────────────────────────
# Spoofing detection
# ──────────────────────────────────────────────────────────────────────────────

def _detect_spoofing(ob_history: list, threshold_btc: float = 5.0) -> dict:
    """
    Spoofing: large orders that appear in the book and then vanish
    within a short window without a trade executing at that level.

    Method:
      1. Identify large levels (> threshold_btc) in an earlier snapshot
      2. Check if they're gone in the latest snapshot
      3. If they disappeared without the price reaching that level → suspected spoof
    """
    if len(ob_history) < 2:
        return {"detected": False, "spoof_bids": [], "spoof_asks": []}

    oldest = ob_history[0]
    newest = ob_history[-1]

    # Time delta
    time_delta_sec = (newest.timestamp - oldest.timestamp) / 1000.0
    if time_delta_sec > config.OB_SPOOF_DISAPPEAR_SEC * 5:
        # Too much time passed, not a spoofing signal
        return {"detected": False, "spoof_bids": [], "spoof_asks": []}

    current_price = (
        float(newest.asks[0][0]) if newest.asks else
        float(newest.bids[0][0]) if newest.bids else 0.0
    )

    def _level_set(order_book_side):
        """price → qty map for large orders."""
        return {
            round(float(p), 0): float(q)
            for p, q in order_book_side
            if float(q) >= threshold_btc
        }

    old_bids = _level_set(oldest.bids)
    new_bids = _level_set(newest.bids)
    old_asks = _level_set(oldest.asks)
    new_asks = _level_set(newest.asks)

    # Large bids that vanished without price moving down to them
    spoof_bids = []
    for price_lvl, qty in old_bids.items():
        if price_lvl not in new_bids and current_price > price_lvl * 1.001:
            spoof_bids.append({"level": price_lvl, "qty_disappeared": qty})

    # Large asks that vanished without price moving up to them
    spoof_asks = []
    for price_lvl, qty in old_asks.items():
        if price_lvl not in new_asks and current_price < price_lvl * 0.999:
            spoof_asks.append({"level": price_lvl, "qty_disappeared": qty})

    detected = bool(spoof_bids or spoof_asks)
    spoof_type = "none"
    if spoof_bids and not spoof_asks:
        spoof_type = "fake_bid_wall"   # bid wall vanished → bearish
    elif spoof_asks and not spoof_bids:
        spoof_type = "fake_ask_wall"   # ask wall vanished → bullish
    elif spoof_bids and spoof_asks:
        spoof_type = "mixed_spoofing"

    return {
        "detected": detected,
        "spoof_type": spoof_type,
        "spoof_bids": spoof_bids[:3],
        "spoof_asks": spoof_asks[:3],
        "time_delta_sec": round(time_delta_sec, 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Order book imbalance
# ──────────────────────────────────────────────────────────────────────────────

def _order_book_imbalance(order_book) -> dict:
    if order_book is None:
        return {"imbalance": 0.0, "bias": "neutral"}
    bid_vol = sum(float(b[1]) for b in order_book.bids[:10])
    ask_vol = sum(float(a[1]) for a in order_book.asks[:10])
    total = bid_vol + ask_vol
    if total == 0:
        return {"imbalance": 0.0, "bias": "neutral"}
    imbalance = (bid_vol - ask_vol) / total
    bias = "bullish" if imbalance > 0.15 else "bearish" if imbalance < -0.15 else "neutral"
    return {
        "imbalance": round(float(imbalance), 4),
        "bid_volume": round(float(bid_vol), 4),
        "ask_volume": round(float(ask_vol), 4),
        "bias": bias,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Agent
# ──────────────────────────────────────────────────────────────────────────────

class VolumeWhaleAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("volume_whale", run_interval_sec=10)
        self.store = store

    async def analyze(self) -> dict:
        df = self.store.get_candles("15m")
        whale_trades = list(self.store.whale_trades)
        order_book = self.store.order_book
        ob_history = self.store.get_order_book_history()
        delta_history = self.store.get_delta_history()

        vol_spike = _volume_spike(df) if not df.empty else {"spike": False, "ratio": 0.0}
        liquidity = _liquidity_zones(df) if not df.empty else []
        whale = _analyze_whale_activity(whale_trades)
        ob_imbalance = _order_book_imbalance(order_book)
        delta = _compute_delta_imbalance(delta_history)
        absorption = _detect_absorption(df) if not df.empty else {"detected": False}
        spoofing = _detect_spoofing(ob_history)

        # ── Composite bias ────────────────────────────────────────────────
        bullish_signals = sum([
            vol_spike["spike"] and whale["behavior"] == "accumulation",
            ob_imbalance["bias"] == "bullish",
            whale["behavior"] == "accumulation",
            delta["delta_bias"] == "bullish",
            delta["divergence"] == "bullish_divergence",
            absorption.get("type") == "bullish_absorption",
            spoofing.get("spoof_type") == "fake_ask_wall",  # ask wall removed → bullish
        ])
        bearish_signals = sum([
            vol_spike["spike"] and whale["behavior"] == "distribution",
            ob_imbalance["bias"] == "bearish",
            whale["behavior"] == "distribution",
            delta["delta_bias"] == "bearish",
            delta["divergence"] == "bearish_divergence",
            absorption.get("type") == "bearish_absorption",
            spoofing.get("spoof_type") == "fake_bid_wall",  # bid wall removed → bearish
        ])
        total = bullish_signals + bearish_signals
        confidence = round(max(bullish_signals, bearish_signals) / total if total else 0.3, 3)
        bias = "bullish" if bullish_signals > bearish_signals else \
               "bearish" if bearish_signals > bullish_signals else "neutral"

        return {
            "volume_spike": vol_spike,
            "liquidity_zones": liquidity,
            "whale_activity": whale,
            "order_book_imbalance": ob_imbalance,
            "delta_imbalance": delta,
            "absorption": absorption,
            "spoofing": spoofing,
            "bias": bias,
            "confidence": confidence,
            "intent": self._intent(vol_spike, whale, delta, absorption, spoofing),
        }

    def _intent(self, vol_spike, whale, delta, absorption, spoofing) -> str:
        if spoofing.get("detected"):
            return f"spoofing_detected_{spoofing.get('spoof_type')}"
        if absorption.get("detected"):
            return f"absorption_{absorption.get('type')}"
        if delta["divergence"] != "none":
            return f"cvd_{delta['divergence']}"
        if whale["behavior"] == "accumulation" and vol_spike["spike"]:
            return "whale_accumulation_with_volume_spike"
        if whale["behavior"] == "distribution" and vol_spike["spike"]:
            return "whale_distribution_with_volume_spike"
        if delta["delta_bias"] != "neutral":
            return f"cvd_bias_{delta['delta_bias']}"
        if vol_spike["spike"]:
            return f"volume_spike_{vol_spike['ratio']:.1f}x"
        return "volume_normal"
