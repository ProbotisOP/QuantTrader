"""
Binance WebSocket streams — price + klines.
"""
import asyncio
import json
import logging

import websockets
import pandas as pd

from config import config
from data.data_store import store

logger = logging.getLogger(__name__)


async def _connect_with_retry(uri: str, handler, max_backoff: int = 60):
    backoff = 1
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20, ping_timeout=20) as ws:
                logger.info(f"WS connected: {uri}")
                backoff = 1
                async for raw in ws:
                    try:
                        await handler(json.loads(raw))
                    except Exception as e:
                        logger.error(f"WS handler error [{uri}]: {e}")
        except (websockets.ConnectionClosed, OSError) as e:
            logger.warning(f"WS disconnected [{uri}]: {e}. Retry in {backoff}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, max_backoff)


async def _handle_agg_trade(msg: dict):
    await store.update_price(float(msg["p"]), int(msg["T"]))


async def _handle_kline(msg: dict):
    k = msg.get("k", {})
    if not k.get("x"):   # only closed candles
        return
    tf = "5m" if k["i"] == "5m" else "15m" if k["i"] == "15m" else None
    if tf is None:
        return
    ts = pd.to_datetime(int(k["t"]), unit="ms", utc=True)
    new_row = {
        "open": float(k["o"]), "high": float(k["h"]),
        "low":  float(k["l"]), "close": float(k["c"]),
        "volume": float(k["v"]),
        "taker_buy_base": float(k.get("V", 0.0)),
    }
    df = store.get_candles(tf)
    if not df.empty:
        df.loc[ts] = new_row
        limit = config.CANDLES_5M if tf == "5m" else config.CANDLES_15M
        if len(df) > limit:
            df = df.iloc[-limit:]
        await store.update_candles(tf, df)


async def start_all_streams():
    logger.info("Starting Binance WebSocket streams...")
    sym = config.SYMBOL_LOWER
    base = config.BINANCE_WS_BASE
    await asyncio.gather(
        _connect_with_retry(f"{base}/{sym}@aggTrade",   _handle_agg_trade),
        _connect_with_retry(f"{base}/{sym}@kline_5m",  _handle_kline),
        _connect_with_retry(f"{base}/{sym}@kline_15m", _handle_kline),
    )
