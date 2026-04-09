"""
Data Loader — fetches OHLCV data from Binance REST API or CSV files.

Supports:
  - Binance REST klines (default — no API key required)
  - Local CSV  (columns: timestamp/open/high/low/close/volume)
  - HTTP CSV URL download
"""
from __future__ import annotations
import io
import logging
import os
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd

logger = logging.getLogger("backtest.loader")

_CACHE_DIR = Path(__file__).parent.parent.parent / "charts" / "backtest_cache"
_BINANCE_REST = "https://api.binance.com/api/v3/klines"

_TF_MS: dict[str, int] = {
    "1m":  60_000,
    "3m":  180_000,
    "5m":  300_000,
    "15m": 900_000,
    "1h":  3_600_000,
    "4h":  14_400_000,
    "1d":  86_400_000,
}


def _ensure_cache_dir() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(symbol: str, tf: str, limit: int) -> Path:
    return _CACHE_DIR / f"{symbol}_{tf}_{limit}.parquet"


def load_csv(path_or_url: str) -> pd.DataFrame:
    """
    Load OHLCV data from a local CSV file or HTTP URL.

    Expected columns (case-insensitive):
        timestamp | open | high | low | close | volume
    Timestamp may be unix ms, unix s, or ISO datetime string.
    """
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        logger.info(f"[loader] Downloading CSV from {path_or_url[:80]}...")
        with httpx.Client(timeout=60, follow_redirects=True) as client:
            r = client.get(path_or_url)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
    else:
        logger.info(f"[loader] Reading CSV {path_or_url}")
        df = pd.read_csv(path_or_url)

    return _normalise_df(df)


def load_binance(
    symbol: str = "BTCUSDT",
    tf: str = "15m",
    limit: int = 1000,
    use_cache: bool = True,
    end_time_ms: Optional[int] = None,
) -> pd.DataFrame:
    """
    Download klines from Binance REST API.
    Returns a DataFrame indexed by UTC open-time with OHLCV columns.
    """
    cache = _cache_path(symbol, tf, limit)
    if use_cache and cache.exists():
        logger.info(f"[loader] Cache hit: {cache.name}")
        return pd.read_parquet(cache)

    logger.info(f"[loader] Fetching {limit} × {tf} klines for {symbol} from Binance…")
    params: dict = {"symbol": symbol, "interval": tf, "limit": min(limit, 1000)}
    if end_time_ms:
        params["endTime"] = end_time_ms

    all_rows: list = []
    fetched = 0
    while fetched < limit:
        batch = min(1000, limit - fetched)
        params["limit"] = batch
        with httpx.Client(timeout=30) as client:
            r = client.get(_BINANCE_REST, params=params)
            r.raise_for_status()
            rows = r.json()
        if not rows:
            break
        all_rows.extend(rows)
        fetched += len(rows)
        if len(rows) < batch:
            break
        # Slide window backward for next fetch
        params["endTime"] = int(rows[0][0]) - 1  # open time of earliest row - 1 ms

    if not all_rows:
        raise RuntimeError(f"[loader] No data returned for {symbol} {tf}")

    df = pd.DataFrame(all_rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    df = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
    df.rename(columns={"open_time": "timestamp"}, inplace=True)
    df = _normalise_df(df)

    _ensure_cache_dir()
    df.to_parquet(cache)
    logger.info(f"[loader] Cached {len(df)} bars → {cache.name}")
    return df


def load_from_store(store, tf: str = "15m") -> pd.DataFrame:
    """Pull data from the live DataStore (in-memory)."""
    return store.get_candles(tf)


def _normalise_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names, parse timestamp, sort, and set index."""
    df.columns = [c.lower().strip() for c in df.columns]

    # Find timestamp column
    ts_col = next(
        (c for c in df.columns if c in ("timestamp", "time", "date", "datetime", "open_time")),
        None,
    )
    if ts_col is None:
        raise ValueError(f"[loader] Cannot find timestamp column. Got: {list(df.columns)}")

    ts = df[ts_col]
    # Detect format
    sample = ts.iloc[0]
    if isinstance(sample, str):
        df.index = pd.to_datetime(ts, utc=True)
    elif sample > 1e12:
        df.index = pd.to_datetime(ts, unit="ms", utc=True)
    else:
        df.index = pd.to_datetime(ts, unit="s", utc=True)

    df.drop(columns=[ts_col], inplace=True)

    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.sort_index(inplace=True)
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    df.index.name = "time"
    return df
