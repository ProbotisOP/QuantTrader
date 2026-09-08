"""
CandleFeed — strict no-lookahead bar iterator.

Yields (candle, history) pairs where history contains only candles
up to and including the current bar. Strategy code NEVER sees the future.
"""
from __future__ import annotations
from typing import Generator, List, Optional
import pandas as pd

from backtest.engine.events import Candle


def df_to_candles(df: pd.DataFrame) -> list[Candle]:
    """Convert a standard OHLCV DataFrame to a list of Candle objects."""
    candles = []
    for ts, row in df.iterrows():
        candles.append(Candle(
            ts     = int(pd.Timestamp(ts).timestamp()),
            open   = float(row["open"]),
            high   = float(row["high"]),
            low    = float(row["low"]),
            close  = float(row["close"]),
            volume = float(row["volume"]),
        ))
    return candles


def candles_to_df(candles: list[Candle]) -> pd.DataFrame:
    """Convert Candle list back to a pandas DataFrame suitable for analyse()."""
    if not candles:
        return pd.DataFrame()
    rows = [
        {"open": c.open, "high": c.high, "low": c.low,
         "close": c.close, "volume": c.volume}
        for c in candles
    ]
    idx = pd.to_datetime([c.ts for c in candles], unit="s", utc=True)
    return pd.DataFrame(rows, index=idx)


class CandleFeed:
    """
    Iterates bars one by one.
    At bar i the strategy sees candles[0..i] — never candles[i+1..].
    """

    def __init__(self, candles: list[Candle]):
        self._candles = candles

    def __len__(self) -> int:
        return len(self._candles)

    @property
    def candles(self) -> list[Candle]:
        return self._candles

    def stream(self, with_history: bool = True
               ) -> Generator[tuple[Candle, Optional[list[Candle]]], None, None]:
        """
        Yield ``(current_candle, history_including_current)``.

        ``with_history=False`` yields ``(candle, None)`` instead. Building the
        history slice costs a copy of up to ``n`` elements on every bar, i.e.
        O(n^2) copying overall — around 1.8 billion element copies at 60k bars,
        which dominates the run even when the caller never reads it. Only the
        incremental signal path needs it.
        """
        if not with_history:
            for candle in self._candles:
                yield candle, None
            return
        for i, candle in enumerate(self._candles):
            yield candle, self._candles[: i + 1]

    def slice(self, start: int, end: int) -> "CandleFeed":
        """Return a sub-feed for walk-forward windowing."""
        return CandleFeed(self._candles[start:end])
