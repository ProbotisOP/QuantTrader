"""
Fetches historical OHLCV from Binance REST API.
No API key required for public market data.
"""
import asyncio
import aiohttp
import pandas as pd
import logging

from config import config

logger = logging.getLogger(__name__)

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore"
]


async def fetch_ohlcv(
    session: aiohttp.ClientSession,
    symbol: str,
    interval: str,
    limit: int,
) -> pd.DataFrame:
    url = f"{config.BINANCE_REST_BASE}/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}

    async with session.get(url, params=params) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise RuntimeError(f"Binance REST error {resp.status}: {text}")
        raw = await resp.json()

    df = pd.DataFrame(raw, columns=KLINE_COLS)
    df = df[["open_time", "open", "high", "low", "close", "volume", "trades",
             "taker_buy_base"]].copy()

    for col in ["open", "high", "low", "close", "volume", "taker_buy_base"]:
        df[col] = df[col].astype(float)
    df["trades"] = df["trades"].astype(int)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)

    logger.info(f"Fetched {len(df)} {interval} candles for {symbol}")
    return df


async def fetch_funding_rate(session: aiohttp.ClientSession, symbol: str) -> float:
    """Fetch latest Binance Futures funding rate (public, no API key)."""
    url = "https://fapi.binance.com/fapi/v1/premiumIndex"
    try:
        async with session.get(url, params={"symbol": symbol}, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status == 200:
                data = await resp.json()
                return float(data.get("lastFundingRate", 0.0))
    except Exception as e:
        logger.debug(f"Funding rate fetch skipped: {e}")
    return 0.0


async def load_all_historical(store) -> None:
    """Load 5m, 15m, and 4H candles + latest perp funding rate into the data store."""
    async with aiohttp.ClientSession() as session:
        df_5m, df_15m, df_4h, funding = await asyncio.gather(
            fetch_ohlcv(session, config.SYMBOL, config.TF_ENTRY, config.CANDLES_5M),
            fetch_ohlcv(session, config.SYMBOL, config.TF_EXECUTION, config.CANDLES_15M),
            fetch_ohlcv(session, config.SYMBOL, config.TF_TREND, config.CANDLES_4H),
            fetch_funding_rate(session, config.SYMBOL),
        )
    await store.update_candles("5m", df_5m)
    await store.update_candles("15m", df_15m)
    await store.update_candles("4h", df_4h)
    await store.update_funding_rate(funding)
    logger.info(f"Historical data loaded (funding={funding*100:.4f}%).")


async def refresh_candles_loop(store, interval_sec: int = 60) -> None:
    """Periodically refresh the most recent candles (all three timeframes) + funding rate."""
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                df_5m, df_15m, df_4h, funding = await asyncio.gather(
                    fetch_ohlcv(session, config.SYMBOL, config.TF_ENTRY, config.CANDLES_5M),
                    fetch_ohlcv(session, config.SYMBOL, config.TF_EXECUTION, config.CANDLES_15M),
                    fetch_ohlcv(session, config.SYMBOL, config.TF_TREND, config.CANDLES_4H),
                    fetch_funding_rate(session, config.SYMBOL),
                )
                await store.update_candles("5m", df_5m)
                await store.update_candles("15m", df_15m)
                await store.update_candles("4h", df_4h)
                await store.update_funding_rate(funding)
            except Exception as e:
                logger.error(f"Candle refresh error: {e}")
            await asyncio.sleep(interval_sec)
