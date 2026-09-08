"""
Historical OHLCV from the Binance REST API. No API key needed for public data.

Two things this now does that it did not before:

* pages past the exchange's 1000-bar cap, so ``CANDLE_LIMITS`` above 1000 works
  instead of silently returning 1000 bars
* runs the same validation as the backtest loader — dedupe, OHLC bounds, sort,
  drop the still-forming bar, report gaps — so the live path cannot be fed data
  the research path would have rejected
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

import aiohttp
import pandas as pd

from config import MAX_KLINES_PER_REQUEST, config

logger = logging.getLogger(__name__)

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]
NUMERIC = ["open", "high", "low", "close", "volume"]


async def _fetch_page(
    session: aiohttp.ClientSession,
    symbol: str,
    interval: str,
    limit: int,
    end_time_ms: Optional[int] = None,
    attempts: int = 4,
) -> list:
    """One klines request, with backoff on rate limits and 5xx."""
    url = f"{config.BINANCE_REST_BASE}/klines"
    params: dict = {"symbol": symbol, "interval": interval, "limit": limit}
    if end_time_ms is not None:
        params["endTime"] = end_time_ms

    delay = 1.0
    for _ in range(attempts):
        async with session.get(url, params=params) as resp:
            if resp.status in (429, 418):
                wait = float(resp.headers.get("Retry-After", delay))
                logger.warning("rate limited (%s) on %s, sleeping %.1fs",
                               resp.status, interval, wait)
                await asyncio.sleep(wait)
                delay = min(delay * 2, 60.0)
                continue
            if resp.status >= 500:
                logger.warning("Binance %s on %s, retrying in %.1fs",
                               resp.status, interval, delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"Binance REST {resp.status}: {text[:200]}")
            return await resp.json()
    raise RuntimeError(f"gave up fetching {interval} klines after {attempts} attempts")


async def fetch_ohlcv(
    session: aiohttp.ClientSession,
    symbol: str,
    interval: str,
    limit: int,
) -> pd.DataFrame:
    """Fetch ``limit`` bars, paging backwards past the 1000-bar cap."""
    rows: list = []
    end: Optional[int] = None
    while len(rows) < limit:
        page = await _fetch_page(
            session, symbol, interval,
            min(MAX_KLINES_PER_REQUEST, limit - len(rows)), end,
        )
        if not page:
            break
        rows = page + rows                      # keep chronological order
        end = int(page[0][0]) - 1
        if len(page) < MAX_KLINES_PER_REQUEST:
            break

    if not rows:
        raise RuntimeError(f"no {interval} data returned for {symbol}")

    df = pd.DataFrame(rows, columns=KLINE_COLS)[["open_time"] + NUMERIC].copy()
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.index.name = "time"
    df = df.drop(columns=["open_time"])

    df = _validate(df, interval)
    logger.info("fetched %d %s candles for %s (%s -> %s)",
                len(df), interval, symbol, df.index[0], df.index[-1])
    return df


def _validate(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Same checks the backtest loader applies. Nothing is interpolated."""
    from backtest.data.loader import drop_forming_bar, report_gaps

    df = df.sort_index()
    before = len(df)
    df = df[~df.index.duplicated(keep="last")]
    if len(df) != before:
        logger.warning("%s: dropped %d duplicate bar(s)", interval, before - len(df))

    before = len(df)
    df = df.dropna(subset=["open", "high", "low", "close"])
    bad = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"]) | (df["high"] < df["close"])
        | (df["low"] > df["open"]) | (df["low"] > df["close"])
        | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    if bad.any():
        logger.warning("%s: dropped %d invalid bar(s)", interval, int(bad.sum()))
        df = df[~bad]
    if len(df) != before:
        logger.warning("%s: %d row(s) removed by validation", interval, before - len(df))

    df = drop_forming_bar(df, interval)
    report_gaps(df, interval)
    if df.empty:
        raise RuntimeError(f"{interval}: no valid bars left after validation")
    return df


async def load_all_historical(store) -> None:
    """Load every configured timeframe into the store, concurrently."""
    tfs = store.timeframes or config.TIMEFRAMES
    async with aiohttp.ClientSession() as session:
        frames = await asyncio.gather(*[
            fetch_ohlcv(session, config.SYMBOL, tf, config.limit_for(tf)) for tf in tfs
        ])
    for tf, df in zip(tfs, frames):
        await store.update_candles(tf, df)
    logger.info("historical data loaded for %s", ", ".join(tfs))


async def refresh_candles_loop(store, interval_sec: Optional[int] = None) -> None:
    """
    Periodically re-fetch the recent tail of every timeframe.

    This is also the gap-recovery path: whatever the WebSocket missed while
    disconnected gets restored here, which is why it keeps running even when the
    streams are healthy.
    """
    interval_sec = interval_sec or config.REFRESH_INTERVAL_SEC
    tfs = store.timeframes or config.TIMEFRAMES
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                frames = await asyncio.gather(*[
                    fetch_ohlcv(session, config.SYMBOL, tf, config.limit_for(tf))
                    for tf in tfs
                ])
                for tf, df in zip(tfs, frames):
                    await store.update_candles(tf, df)
            except asyncio.CancelledError:
                logger.info("candle refresh loop cancelled")
                raise
            except Exception:
                logger.exception("candle refresh failed; will retry")
            await asyncio.sleep(interval_sec)
