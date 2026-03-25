"""
Base agent class. All agents inherit from this.
"""
import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


def _clean(obj):
    """Recursively convert numpy scalars to Python natives for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class BaseAgent(ABC):
    def __init__(self, name: str, run_interval_sec: float = 15.0):
        self.name = name
        self.run_interval = run_interval_sec
        self.last_output: Optional[dict] = None
        self.last_run_ts: float = 0.0
        self.logger = logging.getLogger(f"agent.{name}")

    @abstractmethod
    async def analyze(self) -> dict:
        """Run analysis and return structured JSON output."""
        ...

    async def run_loop(self, store):
        """Agent loop — runs analyze() on interval, saves to store."""
        self.logger.info(f"Agent '{self.name}' started.")
        while True:
            try:
                result = await self.analyze()
                result["agent"] = self.name
                result["ts"] = int(time.time() * 1000)
                result = _clean(result)
                self.last_output = result
                await store.set_agent_output(self.name, result)
                self.logger.debug(f"{self.name}: {result}")
            except Exception as e:
                self.logger.error(f"{self.name} analysis error: {e}", exc_info=True)
            self.last_run_ts = time.time()
            await asyncio.sleep(self.run_interval)
