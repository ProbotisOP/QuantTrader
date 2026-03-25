"""
In-memory data store — single source of truth for all agents.
Thread-safe via asyncio locks.
"""
import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional
import pandas as pd


@dataclass
class Trade:
    price: float
    qty: float
    is_buyer_maker: bool
    timestamp: int  # ms


@dataclass
class OrderBookSnapshot:
    bids: list  # [[price, qty], ...]
    asks: list
    timestamp: int  # ms


@dataclass
class DeltaPoint:
    """Single CVD data point: buy_vol - sell_vol over a window."""
    buy_vol: float
    sell_vol: float
    timestamp: int   # ms
    price: float


class DataStore:
    def __init__(self, max_trades: int = 10000):
        self._lock = asyncio.Lock()

        # Live price
        self.last_price: float = 0.0
        self.last_update_ts: int = 0

        # Recent trades ring buffer (all trades)
        self.recent_trades: deque = deque(maxlen=max_trades)

        # Order book — current snapshot
        self.order_book: Optional[OrderBookSnapshot] = None

        # Order book history for spoofing detection (last N snapshots)
        self.order_book_history: deque = deque(maxlen=30)

        # OHLCV DataFrames (index = open_time UTC)
        self.candles_5m: pd.DataFrame = pd.DataFrame()
        self.candles_15m: pd.DataFrame = pd.DataFrame()
        self.candles_4h: pd.DataFrame = pd.DataFrame()

        # Whale trades (large USD value)
        self.whale_trades: deque = deque(maxlen=500)

        # CVD (Cumulative Volume Delta) — rolling per-minute points
        self.delta_history: deque = deque(maxlen=300)

        # Running delta accumulator (reset every 60s)
        self._delta_accumulator_buy: float = 0.0
        self._delta_accumulator_sell: float = 0.0
        self._delta_window_start_ms: int = 0

        # Agent output cache
        self.agent_outputs: dict = {}

        # Setup lifecycle registry
        self.active_setups: dict = {}  # setup_id → SetupState

    # ──────────────────────────────────────────────────────────────────────
    # Live price
    # ──────────────────────────────────────────────────────────────────────
    async def update_price(self, price: float, ts: int):
        async with self._lock:
            self.last_price = price
            self.last_update_ts = ts

    def get_price(self) -> float:
        return self.last_price

    # ──────────────────────────────────────────────────────────────────────
    # Trade stream + CVD
    # ──────────────────────────────────────────────────────────────────────
    async def add_trade(self, trade: Trade):
        async with self._lock:
            self.recent_trades.append(trade)

            # Accumulate CVD delta
            if trade.is_buyer_maker:
                self._delta_accumulator_sell += trade.qty
            else:
                self._delta_accumulator_buy += trade.qty

            now_ms = trade.timestamp
            if self._delta_window_start_ms == 0:
                self._delta_window_start_ms = now_ms

            # Flush delta point every 60 seconds
            if now_ms - self._delta_window_start_ms >= 60_000:
                pt = DeltaPoint(
                    buy_vol=self._delta_accumulator_buy,
                    sell_vol=self._delta_accumulator_sell,
                    timestamp=now_ms,
                    price=trade.price,
                )
                self.delta_history.append(pt)
                self._delta_accumulator_buy = 0.0
                self._delta_accumulator_sell = 0.0
                self._delta_window_start_ms = now_ms

    async def add_whale_trade(self, trade: Trade):
        async with self._lock:
            self.whale_trades.append(trade)

    def get_recent_trades(self, n: int = 500) -> list:
        trades = list(self.recent_trades)
        return trades[-n:]

    def get_delta_history(self, n: int = 60) -> list:
        pts = list(self.delta_history)
        return pts[-n:]

    # ──────────────────────────────────────────────────────────────────────
    # Order book
    # ──────────────────────────────────────────────────────────────────────
    async def update_order_book(self, bids: list, asks: list, ts: int):
        async with self._lock:
            snap = OrderBookSnapshot(bids=bids, asks=asks, timestamp=ts)
            self.order_book = snap
            self.order_book_history.append(snap)

    def get_order_book_history(self, n: int = 30) -> list:
        history = list(self.order_book_history)
        return history[-n:]

    # ──────────────────────────────────────────────────────────────────────
    # Candles
    # ──────────────────────────────────────────────────────────────────────
    async def update_candles(self, tf: str, df: pd.DataFrame):
        async with self._lock:
            if tf == "5m":
                self.candles_5m = df
            elif tf == "15m":
                self.candles_15m = df
            elif tf == "4h":
                self.candles_4h = df

    def get_candles(self, tf: str) -> pd.DataFrame:
        if tf == "5m":
            return self.candles_5m.copy()
        if tf == "15m":
            return self.candles_15m.copy()
        if tf == "4h":
            return self.candles_4h.copy()
        return pd.DataFrame()

    # ──────────────────────────────────────────────────────────────────────
    # Agent outputs
    # ──────────────────────────────────────────────────────────────────────
    async def set_agent_output(self, agent_name: str, data: dict):
        async with self._lock:
            self.agent_outputs[agent_name] = data

    def get_agent_output(self, agent_name: str) -> Optional[dict]:
        return self.agent_outputs.get(agent_name)

    def get_all_agent_outputs(self) -> dict:
        return dict(self.agent_outputs)

    # ──────────────────────────────────────────────────────────────────────
    # Setup lifecycle registry
    # ──────────────────────────────────────────────────────────────────────
    async def upsert_setup(self, setup_id: str, setup: dict):
        async with self._lock:
            self.active_setups[setup_id] = setup

    async def remove_setup(self, setup_id: str):
        async with self._lock:
            self.active_setups.pop(setup_id, None)

    def get_setups(self) -> dict:
        return dict(self.active_setups)


# Global singleton
store = DataStore()
