"""
Entry Optimization Layer
─────────────────────────
Uses 5m timeframe to find precision entries for setups confirmed on 15m.

Entry types detected:
  breakout_retest  — price broke a level, is now retesting it from above/below
  pullback         — in trend, price pulled back to structure/EMA support
  immediate        — strong breakout candle, enter on close
  wait             — no clean entry available yet

Also confirms 5m micro-structure (HH/HL for longs, LH/LL for shorts).
"""
import numpy as np
import pandas as pd

from agents.base_agent import BaseAgent
from config import config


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


def _detect_5m_microstructure(df5m: pd.DataFrame, direction: str, lookback: int = 10) -> dict:
    """
    Confirm 5m micro-structure aligns with intended trade direction.
    For LONG: higher highs and higher lows forming on 5m.
    For SHORT: lower highs and lower lows.
    """
    if len(df5m) < lookback:
        return {"confirmed": False, "pattern": "insufficient_data"}

    recent = df5m.iloc[-lookback:]
    highs = recent["high"].values
    lows = recent["low"].values

    # Use last 4 pivot-like points (every other candle as proxy)
    hh = all(highs[i] > highs[i - 2] for i in range(2, len(highs), 2) if i >= 2)
    hl = all(lows[i] > lows[i - 2] for i in range(2, len(lows), 2) if i >= 2)
    lh = all(highs[i] < highs[i - 2] for i in range(2, len(highs), 2) if i >= 2)
    ll = all(lows[i] < lows[i - 2] for i in range(2, len(lows), 2) if i >= 2)

    if direction == "LONG":
        confirmed = hh or hl
        pattern = "hh_hl" if (hh and hl) else "hl_only" if hl else "hh_only" if hh else "none"
    else:
        confirmed = lh or ll
        pattern = "lh_ll" if (lh and ll) else "ll_only" if ll else "lh_only" if lh else "none"

    return {"confirmed": confirmed, "pattern": pattern}


def _detect_breakout_retest(
    df5m: pd.DataFrame,
    breakout_level: float,
    direction: str,
    proximity_pct: float,
) -> dict:
    """
    Breakout retest: price previously broke the level, is now
    pulling back close to it, offering a second-chance entry.

    For LONG:  level was resistance, now retesting as support.
    For SHORT: level was support, now retesting as resistance.
    """
    if len(df5m) < 10:
        return {"retest": False, "quality": 0.0}

    recent = df5m.iloc[-15:]
    current_price = float(df5m["close"].iloc[-1])
    proximity = abs(current_price - breakout_level) / breakout_level

    if proximity > proximity_pct * 3:
        return {"retest": False, "quality": 0.0}

    # Check price was on the OTHER side of the level within last 15 5m candles
    if direction == "LONG":
        # Was price above breakout level recently?
        was_above = any(float(c) > breakout_level for c in recent["close"].values[:-3])
        near_level = current_price < breakout_level * (1 + proximity_pct)
        retest = was_above and near_level
    else:
        # Was price below breakout level recently?
        was_below = any(float(c) < breakout_level for c in recent["close"].values[:-3])
        near_level = current_price > breakout_level * (1 - proximity_pct)
        retest = was_below and near_level

    if not retest:
        return {"retest": False, "quality": 0.0}

    # Quality based on proximity tightness
    quality = round(1.0 - (proximity / (proximity_pct * 3)), 3)
    return {
        "retest": True,
        "level": round(breakout_level, 2),
        "proximity_pct": round(proximity * 100, 3),
        "quality": quality,
    }


def _detect_pullback_entry(
    df5m: pd.DataFrame,
    direction: str,
    support_levels: list,
    rsi_zone: tuple,
) -> dict:
    """
    Pullback entry: price in a trend pulls back to a structure level
    or EMA, with RSI cooling down to a neutral zone, then resuming.

    LONG: price pulled to support/EMA, RSI in 42-58 zone, 5m starting to reverse.
    SHORT: price pulled to resistance/EMA, RSI in 42-58 zone, 5m starting to reverse.
    """
    if len(df5m) < 20:
        return {"pullback": False, "quality": 0.0}

    close = df5m["close"]
    ema20_5m = _ema(close, 20)
    rsi_5m = _rsi(close)

    current_price = float(close.iloc[-1])
    current_rsi = float(rsi_5m.iloc[-1])
    current_ema20 = float(ema20_5m.iloc[-1])

    rsi_low, rsi_high = rsi_zone
    rsi_in_zone = rsi_low <= current_rsi <= rsi_high

    # Price near EMA20 on 5m
    ema_proximity = abs(current_price - current_ema20) / current_ema20
    near_ema = ema_proximity < 0.004

    # Price near any support level
    near_support = any(
        abs(current_price - lvl) / lvl < 0.005
        for lvl in support_levels
    ) if support_levels else False

    if direction == "LONG":
        # Want price above EMA, recent pullback (RSI dipped), now recovering
        price_above_ema = current_price > current_ema20 * 0.998
        rsi_was_lower = float(rsi_5m.iloc[-3]) < current_rsi  # RSI recovering
        pullback = (near_ema or near_support) and rsi_in_zone and price_above_ema and rsi_was_lower
    else:
        price_below_ema = current_price < current_ema20 * 1.002
        rsi_was_higher = float(rsi_5m.iloc[-3]) > current_rsi  # RSI declining
        pullback = (near_ema or near_support) and rsi_in_zone and price_below_ema and rsi_was_higher

    if not pullback:
        return {"pullback": False, "quality": 0.0}

    quality = 0.5
    if near_support:
        quality += 0.25
    if near_ema:
        quality += 0.15
    quality = round(min(quality, 1.0), 3)

    return {
        "pullback": True,
        "entry_price": round(current_price, 2),
        "ema20_5m": round(current_ema20, 2),
        "rsi_5m": round(current_rsi, 2),
        "quality": quality,
    }


def _detect_immediate_entry(df5m: pd.DataFrame, direction: str) -> dict:
    """
    Immediate entry: strong breakout candle with volume, close near high (LONG)
    or near low (SHORT). Signals urgency — enter on close.
    """
    if len(df5m) < 5:
        return {"immediate": False, "quality": 0.0}

    last = df5m.iloc[-1]
    candle_size = last["high"] - last["low"]
    avg_size = (df5m["high"] - df5m["low"]).iloc[-10:-1].mean()

    if avg_size == 0:
        return {"immediate": False, "quality": 0.0}

    size_ratio = candle_size / avg_size
    if size_ratio < 1.5:
        return {"immediate": False, "quality": 0.0}

    if direction == "LONG":
        close_pct = (last["close"] - last["low"]) / candle_size if candle_size > 0 else 0
        immediate = close_pct > 0.65  # close in upper 35%
    else:
        close_pct = (last["high"] - last["close"]) / candle_size if candle_size > 0 else 0
        immediate = close_pct > 0.65  # close in lower 35%

    if not immediate:
        return {"immediate": False, "quality": 0.0}

    quality = round(min(0.4 + (size_ratio - 1.5) * 0.1, 0.85), 3)
    return {
        "immediate": True,
        "candle_size_ratio": round(float(size_ratio), 2),
        "quality": quality,
    }


class EntryOptimizerAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("entry_optimizer", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        df5m = self.store.get_candles("5m")
        if df5m.empty or len(df5m) < 20:
            return {
                "entry_type": "wait",
                "entry_price": None,
                "quality": 0.0,
                "microstructure": {},
                "confidence": 0.0,
            }

        strategy = self.store.get_agent_output("strategy") or {}
        structure = self.store.get_agent_output("structure") or {}
        pattern = self.store.get_agent_output("pattern") or {}

        # Determine direction from latest signal
        direction = strategy.get("signal") or strategy.get("direction_considered")
        if not direction or direction == "WAIT":
            return {
                "entry_type": "wait",
                "entry_price": None,
                "quality": 0.0,
                "microstructure": {},
                "confidence": 0.0,
                "intent": "no_direction",
            }

        supports = structure.get("key_support", [])
        resistances = structure.get("key_resistance", [])
        breakout = pattern.get("breakout_setup", {})
        bl = breakout.get("breakout_level") or self.store.get_price()

        # Check entry types in priority order
        micro = _detect_5m_microstructure(df5m, direction)

        retest = _detect_breakout_retest(
            df5m, bl, direction, config.RETEST_PROXIMITY_PCT
        )
        pullback = _detect_pullback_entry(
            df5m, direction,
            supports if direction == "LONG" else resistances,
            config.PULLBACK_RSI_ZONE,
        )
        immediate = _detect_immediate_entry(df5m, direction)

        # Priority: retest > pullback > immediate > wait
        entry_type = "wait"
        entry_price = None
        quality = 0.0

        if retest["retest"] and retest["quality"] > 0.5:
            entry_type = "breakout_retest"
            entry_price = round(bl, 2)
            quality = retest["quality"]
        elif pullback["pullback"] and pullback["quality"] > 0.4:
            entry_type = "pullback"
            entry_price = pullback.get("entry_price")
            quality = pullback["quality"]
        elif immediate["immediate"]:
            entry_type = "immediate"
            entry_price = round(float(df5m["close"].iloc[-1]), 2)
            quality = immediate["quality"]

        # Microstructure confirmation bonus
        if micro["confirmed"] and entry_type != "wait":
            quality = round(min(quality + 0.10, 1.0), 3)

        return {
            "direction": direction,
            "entry_type": entry_type,
            "entry_price": entry_price,
            "quality": quality,
            "microstructure": micro,
            "retest": retest,
            "pullback": pullback,
            "immediate": immediate,
            "confidence": quality,
            "intent": self._intent(entry_type, micro, quality),
        }

    def _intent(self, entry_type: str, micro: dict, quality: float) -> str:
        micro_str = f"_micro_{micro['pattern']}" if micro.get("confirmed") else ""
        return f"entry_{entry_type}_quality_{quality:.2f}{micro_str}"
