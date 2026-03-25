"""
Setup Lifecycle Tracker
────────────────────────
Tracks each potential trade setup across time through states:
  forming → confirming → triggered → invalidated

A setup is created when raw confluence > SETUP_FORMING_SCORE.
It tracks how the score evolves, detects confirming conditions,
and marks invalidation when price contradicts the setup.

Each setup is keyed by: direction + breakout_level (rounded)
so the same setup isn't double-counted.
"""
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from agents.base_agent import BaseAgent
from config import config


@dataclass
class SetupSnapshot:
    ts: float
    score: float
    price: float
    state: str


@dataclass
class Setup:
    id: str
    direction: str               # LONG | SHORT
    state: str                   # forming | confirming | triggered | invalidated
    entry_zone: list
    stop_loss: float
    breakout_level: float
    initial_score: float
    current_score: float
    peak_score: float
    formed_at: float
    confirmed_at: Optional[float]
    triggered_at: Optional[float]
    invalidated_at: Optional[float]
    invalidation_reason: Optional[str]
    history: list = field(default_factory=list)  # list[SetupSnapshot]


def _setup_key(direction: str, level: float) -> str:
    return f"{direction}_{round(level, -1)}"


class SetupLifecycleAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("setup_lifecycle", run_interval_sec=15)
        self.store = store
        # Local registry (persisted to store.active_setups)
        self._setups: dict[str, Setup] = {}

    async def analyze(self) -> dict:
        outputs = self.store.get_all_agent_outputs()
        strategy = outputs.get("strategy", {})
        pattern = outputs.get("pattern", {})
        structure = outputs.get("structure", {})
        adaptive = outputs.get("adaptive_confidence", {})

        current_price = self.store.get_price()
        now = time.time()
        threshold = adaptive.get("threshold", config.MIN_TRADE_CONFIDENCE)

        raw_score = strategy.get("confidence", 0.0) if strategy.get("signal") == "WAIT" else \
                    strategy.get("confidence", 0.0)
        direction = strategy.get("direction_considered") or strategy.get("signal")

        if not direction or direction == "WAIT":
            direction = None

        # Get potential key level from pattern
        breakout = pattern.get("breakout_setup", {})
        bl = breakout.get("breakout_level") or current_price
        supports = structure.get("key_support", [current_price * 0.98])
        resistances = structure.get("key_resistance", [current_price * 1.02])

        # ── Create or update setup ────────────────────────────────────────
        if direction and raw_score >= config.SETUP_FORMING_SCORE:
            key = _setup_key(direction, bl)
            sl = supports[0] if direction == "LONG" and supports else \
                 resistances[0] if direction == "SHORT" and resistances else \
                 current_price * (0.98 if direction == "LONG" else 1.02)

            if key not in self._setups:
                setup = Setup(
                    id=str(uuid.uuid4())[:8],
                    direction=direction,
                    state="forming",
                    entry_zone=[round(bl * 0.998, 2), round(bl * 1.002, 2)],
                    stop_loss=round(sl, 2),
                    breakout_level=round(bl, 2),
                    initial_score=raw_score,
                    current_score=raw_score,
                    peak_score=raw_score,
                    formed_at=now,
                    confirmed_at=None,
                    triggered_at=None,
                    invalidated_at=None,
                    invalidation_reason=None,
                )
                self._setups[key] = setup
            else:
                setup = self._setups[key]
                setup.current_score = raw_score
                setup.peak_score = max(setup.peak_score, raw_score)

            # Append snapshot
            setup.history.append(SetupSnapshot(
                ts=now, score=raw_score, price=current_price, state=setup.state
            ))

            # State transitions
            confirming_threshold = threshold * config.SETUP_CONFIRMING_RATIO
            if setup.state == "forming" and raw_score >= confirming_threshold:
                setup.state = "confirming"
                setup.confirmed_at = now

            if setup.state == "confirming" and raw_score >= threshold:
                setup.state = "triggered"
                setup.triggered_at = now

        # ── Check for invalidations ───────────────────────────────────────
        expired_keys = []
        for key, setup in self._setups.items():
            if setup.state in ("triggered", "invalidated"):
                # Clean up old completed setups after 2 hours
                if now - (setup.triggered_at or setup.formed_at) > 7200:
                    expired_keys.append(key)
                continue

            age = now - setup.formed_at
            reason = None

            # Time limit
            if age > config.SETUP_MAX_AGE_SEC:
                reason = f"Setup expired after {age/3600:.1f}h"

            # Price broke against stop loss level
            elif setup.direction == "LONG" and current_price < setup.stop_loss:
                reason = f"Price {current_price:.2f} broke below SL {setup.stop_loss}"
            elif setup.direction == "SHORT" and current_price > setup.stop_loss:
                reason = f"Price {current_price:.2f} broke above SL {setup.stop_loss}"

            # Score collapsed
            elif setup.current_score < 0.30 and setup.peak_score > 0.50:
                reason = "Confluence score collapsed"

            if reason:
                setup.state = "invalidated"
                setup.invalidated_at = now
                setup.invalidation_reason = reason

        for key in expired_keys:
            del self._setups[key]

        # Persist to shared store
        for key, s in self._setups.items():
            await self.store.upsert_setup(key, {
                "id": s.id,
                "direction": s.direction,
                "state": s.state,
                "entry_zone": s.entry_zone,
                "stop_loss": s.stop_loss,
                "breakout_level": s.breakout_level,
                "current_score": s.current_score,
                "peak_score": s.peak_score,
                "age_sec": round(now - s.formed_at),
                "confirmed_at": s.confirmed_at,
                "triggered_at": s.triggered_at,
                "invalidated_at": s.invalidated_at,
                "invalidation_reason": s.invalidation_reason,
            })

        # Summary
        active = [s for s in self._setups.values() if s.state != "invalidated"]
        triggered = [s for s in active if s.state == "triggered"]
        confirming = [s for s in active if s.state == "confirming"]
        forming = [s for s in active if s.state == "forming"]

        return {
            "active_setups": len(active),
            "triggered": len(triggered),
            "confirming": len(confirming),
            "forming": len(forming),
            "setups": [
                {
                    "id": s.id,
                    "direction": s.direction,
                    "state": s.state,
                    "score": round(s.current_score, 3),
                    "peak_score": round(s.peak_score, 3),
                    "age_sec": round(now - s.formed_at),
                    "breakout_level": s.breakout_level,
                }
                for s in active
            ],
            "confidence": 1.0,
            "intent": self._intent(triggered, confirming),
        }

    def _intent(self, triggered: list, confirming: list) -> str:
        if triggered:
            dirs = [s.direction for s in triggered]
            return f"setup_triggered_{'_'.join(dirs)}"
        if confirming:
            dirs = [s.direction for s in confirming]
            return f"setup_confirming_{'_'.join(dirs)}"
        return "no_active_setups"
