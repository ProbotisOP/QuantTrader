"""
Binance WebSocket streams:
  - Aggregate trade stream  (live price + trade data)
  - Depth stream            (order book top 20)
  - Kline stream            (15m candles real-time)

No API key required — all public streams.
"""
import asyncio
import json
import logging
import time
from typing import Optional

import websockets

from config import config
from data.data_store import Trade, store

logger = logging.getLogger(__name__)


async def _connect_with_retry(uri: str, handler, max_backoff: int = 60):
    """Connect to a WS stream, reconnect on disconnect with exponential backoff."""
    backoff = 1
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20, ping_timeout=20) as ws:
                logger.info(f"WS connected: {uri}")
                backoff = 1  # reset on successful connect
                async for raw in ws:
                    try:
                        msg = json.loads(raw)
                        await handler(msg)
                    except Exception as e:
                        logger.error(f"WS handler error [{uri}]: {e}")
        except (websockets.ConnectionClosed, OSError) as e:
            logger.warning(f"WS disconnected [{uri}]: {e}. Reconnecting in {backoff}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, max_backoff)


# ──────────────────────────────────────────────────────────────────────────────
# AGGREGATE TRADE STREAM  → live price + whale detection
# ──────────────────────────────────────────────────────────────────────────────
async def _handle_agg_trade(msg: dict):
    price = float(msg["p"])
    qty = float(msg["q"])
    is_buyer_maker = msg["m"]
    ts = int(msg["T"])

    usd_value = price * qty

    await store.update_price(price, ts)

    trade = Trade(price=price, qty=qty, is_buyer_maker=is_buyer_maker, timestamp=ts)
    await store.add_trade(trade)

    if usd_value >= config.WHALE_THRESHOLD_USD:
        await store.add_whale_trade(trade)
        direction = "SELL" if is_buyer_maker else "BUY"
        logger.info(
            f"🐋 WHALE {direction} | ${usd_value:,.0f} | {qty:.4f} BTC @ {price:,.2f}"
        )


async def stream_trades():
    uri = f"{config.BINANCE_WS_BASE}/{config.SYMBOL_LOWER}@aggTrade"
    await _connect_with_retry(uri, _handle_agg_trade)


# ──────────────────────────────────────────────────────────────────────────────
# DEPTH STREAM  → order book top-20
# ──────────────────────────────────────────────────────────────────────────────
async def _handle_depth(msg: dict):
    bids = [[float(p), float(q)] for p, q in msg.get("bids", [])]
    asks = [[float(p), float(q)] for p, q in msg.get("asks", [])]
    await store.update_order_book(bids, asks, int(time.time() * 1000))


async def stream_depth():
    uri = f"{config.BINANCE_WS_BASE}/{config.SYMBOL_LOWER}@depth20@100ms"
    await _connect_with_retry(uri, _handle_depth)


# ──────────────────────────────────────────────────────────────────────────────
# KLINE STREAM  → real-time 15m candle updates (closed candles only)
# ──────────────────────────────────────────────────────────────────────────────
async def _handle_kline(msg: dict):
    k = msg.get("k", {})
    if not k.get("x"):  # x = is_kline_closed
        return

    import pandas as pd
    from data.data_store import store as ds

    new_row = {
        "open": float(k["o"]),
        "high": float(k["h"]),
        "low": float(k["l"]),
        "close": float(k["c"]),
        "volume": float(k["v"]),
        "trades": int(k["n"]),
    }
    ts = pd.to_datetime(int(k["t"]), unit="ms", utc=True)

    df = ds.get_candles("15m")
    if not df.empty:
        df.loc[ts] = new_row
        # Keep last N candles
        if len(df) > config.CANDLES_15M:
            df = df.iloc[-config.CANDLES_15M:]
        await ds.update_candles("15m", df)
        logger.debug(f"15m kline closed @ {ts}: close={new_row['close']}")


async def stream_klines_15m():
    uri = f"{config.BINANCE_WS_BASE}/{config.SYMBOL_LOWER}@kline_15m"
    await _connect_with_retry(uri, _handle_kline)


# ──────────────────────────────────────────────────────────────────────────────
# Start all streams
# ──────────────────────────────────────────────────────────────────────────────
async def start_all_streams():
    logger.info("Starting Binance WebSocket streams...")
    await asyncio.gather(
        stream_trades(),
        stream_depth(),
        stream_klines_15m(),
    )
