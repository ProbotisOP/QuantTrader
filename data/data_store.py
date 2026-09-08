"""
In-memory market data store.

Keyed by timeframe rather than by three hard-coded attributes, so adding or
changing a timeframe is configuration rather than a code change.

Concurrency: readers get an immutable snapshot. The previous version handed out
the live DataFrame object, which the WebSocket handler then mutated in place
while the REST refresh loop replaced it wholesale — a genuine race, with the
asyncio lock decorative because the getters bypassed it entirely.

Staleness: ``last_update_ts`` was recorded but never checked. A feed that goes
quiet now reports as stale instead of silently serving a frozen price forever.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

import pandas as pd

logger = logging.getLogger("data_store")

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


class DataStore:
    def __init__(self, timeframes: tuple[str, ...] = (), stale_after_sec: int = 120):
        self._lock = asyncio.Lock()
        self._timeframes = tuple(timeframes)
        self._stale_after = stale_after_sec
        self._candles: dict[str, pd.DataFrame] = {tf: pd.DataFrame() for tf in timeframes}
        self._last_price: float = 0.0
        self._last_price_ts: int = 0          # exchange event time, ms
        self._last_price_local: float = 0.0   # local monotonic-ish wall clock, s
        self._bar_updates: dict[str, int] = {tf: 0 for tf in timeframes}

    # ── Timeframes ────────────────────────────────────────────────────────────

    @property
    def timeframes(self) -> tuple[str, ...]:
        return self._timeframes

    def knows(self, tf: str) -> bool:
        return tf in self._candles

    # ── Price ─────────────────────────────────────────────────────────────────

    async def update_price(self, price: float, ts: int) -> None:
        if price <= 0:
            logger.warning("ignoring non-positive price %s", price)
            return
        async with self._lock:
            self._last_price = float(price)
            self._last_price_ts = int(ts)
            self._last_price_local = time.time()

    def get_price(self) -> float:
        return self._last_price

    def price_age_sec(self) -> Optional[float]:
        """Seconds since the last tick, or None if none has arrived."""
        if not self._last_price_local:
            return None
        return time.time() - self._last_price_local

    def is_stale(self) -> bool:
        """
        True when the price feed has gone quiet for longer than configured.

        Callers must consult this before trading on ``get_price()``: a frozen
        price looks exactly like a calm market.
        """
        age = self.price_age_sec()
        return age is None or age > self._stale_after

    # ── Candles ───────────────────────────────────────────────────────────────

    async def update_candles(self, tf: str, df: pd.DataFrame) -> None:
        if tf not in self._candles:
            logger.warning("dropping candles for unconfigured timeframe %s", tf)
            return
        async with self._lock:
            self._candles[tf] = df.copy(deep=False)
            self._bar_updates[tf] += 1

    async def upsert_bar(self, tf: str, ts: pd.Timestamp, row: dict, limit: int) -> bool:
        """
        Insert or replace one closed bar.

        Builds a new frame rather than mutating the stored one, so a reader
        holding a snapshot never sees a half-written row. Missing OHLCV keys are
        rejected: writing a partial dict into a wider frame is what silently
        filled ``trades`` and ``taker_buy_base`` with NaN on every live candle.
        """
        missing = [c for c in OHLCV_COLUMNS if c not in row]
        if missing:
            logger.error("refusing partial bar for %s, missing %s", tf, missing)
            return False
        if tf not in self._candles:
            logger.warning("dropping bar for unconfigured timeframe %s", tf)
            return False

        async with self._lock:
            cur = self._candles[tf]
            new = pd.DataFrame([{c: float(row[c]) for c in OHLCV_COLUMNS}],
                              index=pd.DatetimeIndex([ts], name="time"))
            if cur.empty:
                merged = new
            else:
                keep = [c for c in OHLCV_COLUMNS if c in cur.columns]
                merged = pd.concat([cur[keep], new.reindex(columns=keep)])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            if limit > 0 and len(merged) > limit:
                merged = merged.iloc[-limit:]
            self._candles[tf] = merged
            self._bar_updates[tf] += 1
        return True

    def get_candles(self, tf: str) -> pd.DataFrame:
        """
        A snapshot the caller may read freely.

        Shallow-copied: the returned object cannot be swapped underneath the
        caller, and the store never mutates a frame it has handed out.
        """
        df = self._candles.get(tf)
        return pd.DataFrame() if df is None or df.empty else df.copy(deep=False)

    def bar_count(self, tf: str) -> int:
        df = self._candles.get(tf)
        return 0 if df is None else len(df)

    def last_bar_time(self, tf: str) -> Optional[pd.Timestamp]:
        df = self._candles.get(tf)
        return None if df is None or df.empty else df.index[-1]

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def health(self) -> dict:
        return {
            "price": self._last_price,
            "price_event_ts": self._last_price_ts,
            "price_age_sec": (round(self.price_age_sec(), 1)
                              if self.price_age_sec() is not None else None),
            "stale": self.is_stale(),
            "timeframes": {
                tf: {
                    "bars": self.bar_count(tf),
                    "last_bar": (str(self.last_bar_time(tf))
                                 if self.last_bar_time(tf) is not None else None),
                    "updates": self._bar_updates.get(tf, 0),
                }
                for tf in self._timeframes
            },
        }


def _build_default_store() -> DataStore:
    from config import config
    return DataStore(timeframes=config.TIMEFRAMES,
                     stale_after_sec=config.STALE_FEED_SEC)


store = _build_default_store()
