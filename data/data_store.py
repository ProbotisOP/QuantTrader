"""
In-memory data store — price + candles only.
"""
import asyncio
from typing import Optional
import pandas as pd


class DataStore:
    def __init__(self):
        self._lock = asyncio.Lock()
        self.last_price: float = 0.0
        self.last_update_ts: int = 0
        self.funding_rate: float = 0.0
        self.candles_5m:  pd.DataFrame = pd.DataFrame()
        self.candles_15m: pd.DataFrame = pd.DataFrame()
        self.candles_4h:  pd.DataFrame = pd.DataFrame()

    async def update_price(self, price: float, ts: int):
        async with self._lock:
            self.last_price = price
            self.last_update_ts = ts

    def get_price(self) -> float:
        return self.last_price

    async def update_funding_rate(self, rate: float):
        async with self._lock:
            self.funding_rate = rate

    def get_funding_rate(self) -> float:
        return self.funding_rate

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
            return self.candles_5m
        if tf == "15m":
            return self.candles_15m
        if tf == "4h":
            return self.candles_4h
        return pd.DataFrame()


store = DataStore()
