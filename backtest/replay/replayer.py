"""
Live Replay Engine

Replays a completed BacktestResult bar-by-bar over a WebSocket,
with pause / resume / speed control.

State machine:  IDLE → RUNNING ↔ PAUSED → DONE
"""
from __future__ import annotations
import asyncio
import logging
from enum import Enum
from typing import Optional

logger = logging.getLogger("backtest.replay")


class ReplayState(str, Enum):
    IDLE    = "idle"
    RUNNING = "running"
    PAUSED  = "paused"
    DONE    = "done"


class Replayer:
    """
    Async replayer — holds the replay state for one backtest run.
    Multiple WebSocket clients can subscribe to updates via asyncio.Queue.
    """

    def __init__(self):
        self.state: ReplayState        = ReplayState.IDLE
        self._candles:  list[dict]     = []
        self._equity:   list[dict]     = []
        self._trades:   list[dict]     = []
        self._signals:  list[dict]     = []
        self._speed:    float          = 10.0   # bars per second
        self._task:     Optional[asyncio.Task] = None
        self._subscribers: list[asyncio.Queue] = []
        self._current_bar: int         = 0
        self._pause_event              = asyncio.Event()
        self._pause_event.set()        # not paused initially

    # ── Control ───────────────────────────────────────────────────────────────

    def load(self, result) -> None:
        """Load a BacktestResult for replay."""
        self._candles  = result.candles
        self._equity   = result.equity_curve
        self._trades   = result.trades
        self._signals  = result.signals
        self._speed    = result.config.replay_speed
        self._current_bar = 0
        self.state     = ReplayState.IDLE
        logger.info(f"[replay] Loaded {len(self._candles)} bars")

    def start(self) -> None:
        if self.state in (ReplayState.RUNNING, ReplayState.PAUSED):
            return
        self._current_bar = 0
        self.state = ReplayState.RUNNING
        self._pause_event.set()
        self._task = asyncio.create_task(self._run())
        logger.info("[replay] Started")

    def pause(self) -> None:
        if self.state == ReplayState.RUNNING:
            self.state = ReplayState.PAUSED
            self._pause_event.clear()
            logger.info("[replay] Paused")

    def resume(self) -> None:
        if self.state == ReplayState.PAUSED:
            self.state = ReplayState.RUNNING
            self._pause_event.set()
            logger.info("[replay] Resumed")

    def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
        self.state = ReplayState.IDLE
        self._pause_event.set()
        logger.info("[replay] Stopped")

    def set_speed(self, bars_per_sec: float) -> None:
        self._speed = max(0.1, min(bars_per_sec, 200.0))

    def seek(self, bar_index: int) -> None:
        """Jump to a specific bar (valid only while paused)."""
        if self.state == ReplayState.PAUSED:
            self._current_bar = max(0, min(bar_index, len(self._candles) - 1))

    # ── Subscription ──────────────────────────────────────────────────────────

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers = [s for s in self._subscribers if s is not q]

    # ── Internal loop ─────────────────────────────────────────────────────────

    async def _run(self) -> None:
        n = len(self._candles)
        sig_by_ts = {s["ts"]: s for s in self._signals}
        # Key trades by close_ts so future exit price/PnL are never leaked before closure
        trade_by_close_ts: dict[int, list[dict]] = {}
        for t in self._trades:
            k = t.get("close_ts") or t.get("open_ts", 0)
            trade_by_close_ts.setdefault(k, []).append(t)

        while self._current_bar < n:
            await self._pause_event.wait()

            if self.state not in (ReplayState.RUNNING, ReplayState.PAUSED):
                break

            bar = self._candles[self._current_bar]
            eq  = self._equity[self._current_bar] if self._current_bar < len(self._equity) else {}

            payload = {
                "type":       "bar",
                "bar_index":  self._current_bar,
                "total_bars": n,
                "candle":     bar,
                "equity":     eq,
                "signal":     sig_by_ts.get(bar["t"]),
                "trades":     trade_by_close_ts.get(bar["t"], []),
                "state":      self.state.value,
            }

            self._broadcast(payload)
            self._current_bar += 1

            if self._speed > 0:
                await asyncio.sleep(1.0 / self._speed)

        self.state = ReplayState.DONE
        self._broadcast({"type": "done", "state": "done"})
        logger.info("[replay] Done")

    def _broadcast(self, payload: dict) -> None:
        dead = []
        for q in self._subscribers:
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for d in dead:
            self._subscribers.remove(d)

    # ── Snapshot ──────────────────────────────────────────────────────────────

    def status(self) -> dict:
        return {
            "state":       self.state.value,
            "current_bar": self._current_bar,
            "total_bars":  len(self._candles),
            "speed":       self._speed,
        }


# Global singleton
replayer = Replayer()
