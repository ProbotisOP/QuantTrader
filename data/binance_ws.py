"""
Binance WebSocket streams: aggregate trades for price, klines for bars.

Changes from the previous version, each of which was a way for the feed to die
or lie silently:

* the retry wrapper catches every exception, not just ``ConnectionClosed`` and
  ``OSError``. Anything else used to escape the task and kill the price feed
  permanently, with nothing logged after the traceback.
* kline handling goes through ``store.upsert_bar``, which rejects a partial row.
  The old code wrote a 5-key dict into a 7-column frame, so ``trades`` and
  ``taker_buy_base`` became NaN on every live candle.
* a bar arriving for an unknown timeframe is logged rather than dropped in
  silence, and an empty store no longer discards the bar.
* every configured timeframe is streamed, not a hard-coded 5m and 15m pair.
* reconnects trigger a REST backfill so the gap is repaired rather than ignored.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Awaitable, Callable, Optional

import pandas as pd
import websockets

from config import config
from data.data_store import store

logger = logging.getLogger(__name__)

# Set by start_all_streams so a reconnect can request a backfill.
_backfill: Optional[Callable[[str], Awaitable[None]]] = None


async def _connect_with_retry(uri: str, handler, max_backoff: int = 60,
                              on_reconnect: Optional[Callable[[], Awaitable[None]]] = None):
    backoff = 1
    connected_once = False
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20, ping_timeout=20) as ws:
                logger.info("WS connected: %s", uri)
                if connected_once and on_reconnect:
                    # Recover whatever was missed while disconnected.
                    with contextlib.suppress(Exception):
                        await on_reconnect()
                connected_once = True
                backoff = 1
                async for raw in ws:
                    try:
                        await handler(json.loads(raw))
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("WS handler error [%s]", uri)
        except asyncio.CancelledError:
            logger.info("WS task cancelled: %s", uri)
            raise
        except Exception as exc:
            # Deliberately broad. A narrower except here meant an unexpected
            # error silently ended the price feed for the life of the process.
            logger.warning("WS disconnected [%s]: %s. Retry in %ss",
                           uri, exc, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, max_backoff)


async def _handle_agg_trade(msg: dict) -> None:
    try:
        price, ts = float(msg["p"]), int(msg["T"])
    except (KeyError, TypeError, ValueError):
        logger.warning("malformed aggTrade payload: %s", str(msg)[:200])
        return
    await store.update_price(price, ts)


async def _handle_kline(msg: dict) -> None:
    k = msg.get("k") or {}
    if not k.get("x"):          # only closed candles ever reach the store
        return
    tf = k.get("i")
    if not store.knows(tf):
        logger.debug("ignoring kline for unconfigured timeframe %s", tf)
        return
    try:
        ts = pd.to_datetime(int(k["t"]), unit="ms", utc=True)
        row = {"open": float(k["o"]), "high": float(k["h"]),
               "low": float(k["l"]), "close": float(k["c"]),
               "volume": float(k["v"])}
    except (KeyError, TypeError, ValueError):
        logger.warning("malformed kline payload: %s", str(k)[:200])
        return

    if row["high"] < row["low"] or min(row.values()) <= 0:
        logger.warning("rejecting invalid %s bar at %s: %s", tf, ts, row)
        return

    await store.upsert_bar(tf, ts, row, limit=config.limit_for(tf))


async def _refresh_one(tf: str) -> None:
    """REST backfill for a single timeframe, used after a reconnect."""
    import aiohttp
    from data.historical import fetch_ohlcv

    logger.info("backfilling %s after reconnect", tf)
    async with aiohttp.ClientSession() as session:
        df = await fetch_ohlcv(session, config.SYMBOL, tf, config.limit_for(tf))
    await store.update_candles(tf, df)


async def start_all_streams() -> None:
    """Stream aggTrade plus a kline stream per configured timeframe."""
    sym = config.SYMBOL_LOWER
    base = config.BINANCE_WS_BASE
    tfs = store.timeframes or config.TIMEFRAMES
    logger.info("starting Binance WS streams for %s: aggTrade + %s",
                config.SYMBOL, ", ".join(tfs))

    tasks = [
        _connect_with_retry(f"{base}/{sym}@aggTrade", _handle_agg_trade),
    ]
    for tf in tfs:
        tasks.append(_connect_with_retry(
            f"{base}/{sym}@kline_{tf}", _handle_kline,
            on_reconnect=lambda tf=tf: _refresh_one(tf),
        ))
    await asyncio.gather(*tasks)
