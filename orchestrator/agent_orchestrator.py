"""
Agent Orchestrator — Extended
──────────────────────────────
Boot order matters for dependency flow:

Tier 1 (data-only, no agent deps):
  structure, pattern, indicators, volume_whale, sentiment

Tier 2 (depends on Tier 1):
  adaptive_confidence, entry_optimizer

Tier 3 (depends on Tier 2):
  trade_quality

Tier 4 (depends on all):
  strategy → setup_lifecycle (reads strategy output)
"""
import asyncio
import logging
from collections import deque
from typing import Optional

from agents.market_structure import MarketStructureAgent
from agents.pattern_intelligence import PatternIntelligenceAgent
from agents.indicator_agent import IndicatorAgent
from agents.volume_whale import VolumeWhaleAgent
from agents.news_sentiment import NewsSentimentAgent
from agents.risk_management import RiskManagementAgent
from agents.adaptive_confidence import AdaptiveConfidenceAgent
from agents.entry_optimizer import EntryOptimizerAgent
from agents.trade_quality import TradeQualityAgent
from agents.strategy_agent import StrategyAgent
from agents.setup_lifecycle import SetupLifecycleAgent

logger = logging.getLogger("orchestrator")


class AgentOrchestrator:
    def __init__(self, store):
        self.store = store

        # All agents — dict preserves insertion order (Python 3.7+)
        self.agents = {
            # Tier 1
            "structure":        MarketStructureAgent(store),
            "pattern":          PatternIntelligenceAgent(store),
            "indicators":       IndicatorAgent(store),
            "volume_whale":     VolumeWhaleAgent(store),
            "sentiment":        NewsSentimentAgent(store),
            "risk":             RiskManagementAgent(store),
            # Tier 2
            "adaptive_confidence": AdaptiveConfidenceAgent(store),
            "entry_optimizer":  EntryOptimizerAgent(store),
            # Tier 3
            "trade_quality":    TradeQualityAgent(store),
            # Tier 4
            "strategy":         StrategyAgent(store),
            "setup_lifecycle":  SetupLifecycleAgent(store),
        }

        self.signal_history: deque = deque(maxlen=50)
        self._running = False

    async def start(self):
        self._running = True
        logger.info("Starting all agents...")

        tasks = [
            asyncio.create_task(agent.run_loop(self.store), name=name)
            for name, agent in self.agents.items()
        ]
        tasks.append(asyncio.create_task(self._signal_watcher(), name="signal_watcher"))

        await asyncio.gather(*tasks, return_exceptions=True)

    async def _signal_watcher(self):
        last_logged_ts = 0
        while True:
            signal = self.store.get_agent_output("strategy")
            if signal:
                sig_ts = signal.get("ts", 0)
                action = signal.get("signal", "WAIT")
                if action in ("LONG", "SHORT") and sig_ts != last_logged_ts:
                    last_logged_ts = sig_ts
                    self.signal_history.append(signal)
                    self._log_signal(signal)
            await asyncio.sleep(5)

    def _log_signal(self, signal: dict):
        action     = signal.get("signal")
        conf       = signal.get("confidence", 0)
        regime     = signal.get("regime", "unknown")
        entry      = signal.get("entry_zone", [])
        entry_src  = signal.get("entry_source", "")
        sl         = signal.get("stop_loss")
        tp         = signal.get("take_profit", [])
        rr         = signal.get("risk_reward")
        threshold  = signal.get("adaptive_threshold")
        quality    = signal.get("quality", {})
        reasons    = signal.get("reasoning", [])

        logger.info("=" * 72)
        logger.info(
            f"  SIGNAL: {action}  |  Confidence: {conf:.1%}  |  R:R {rr}  |  "
            f"Regime: {regime.upper()}  |  Threshold: {threshold:.2f}"
        )
        logger.info(
            f"  Quality: {quality.get('grade')} ({quality.get('score', 0):.2f})  |  "
            f"Size multiplier: {quality.get('size_multiplier', 1.0):.1f}x  |  "
            f"Entry: {entry_src}"
        )
        logger.info(f"  Entry Zone : {entry}")
        logger.info(f"  Stop Loss  : {sl}")
        logger.info(f"  Take Profit: {tp}")
        logger.info("  Reasoning  :")
        for r in reasons:
            logger.info(f"    + {r}")
        inv = signal.get("invalidated_if")
        if inv:
            logger.info(f"  Invalidated: {inv}")
        logger.info("=" * 72)

    def get_latest_signal(self) -> Optional[dict]:
        return self.store.get_agent_output("strategy")

    def get_signal_history(self) -> list:
        return list(self.signal_history)

    def get_agent_status(self) -> dict:
        status = {}
        for name, agent in self.agents.items():
            output = self.store.get_agent_output(name) or {}
            status[name] = {
                "last_run_ts": agent.last_run_ts,
                "confidence": output.get("confidence", 0),
                "intent": output.get("intent", "pending"),
                "error": output.get("error"),
            }
        return status

    def get_intelligence_snapshot(self) -> dict:
        """Full intelligence snapshot for the /market endpoint."""
        outputs = self.store.get_all_agent_outputs()
        return {
            "regime": outputs.get("adaptive_confidence", {}).get("regime", "unknown"),
            "threshold": outputs.get("adaptive_confidence", {}).get("threshold"),
            "adaptive_factors": outputs.get("adaptive_confidence", {}).get("factors", {}),
            "setups": outputs.get("setup_lifecycle", {}).get("setups", []),
            "entry_optimizer": outputs.get("entry_optimizer", {}),
            "trade_quality": outputs.get("trade_quality", {}),
            "delta_imbalance": outputs.get("volume_whale", {}).get("delta_imbalance", {}),
            "absorption": outputs.get("volume_whale", {}).get("absorption", {}),
            "spoofing": outputs.get("volume_whale", {}).get("spoofing", {}),
        }
