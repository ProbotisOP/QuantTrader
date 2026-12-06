"""
Data Loader — fetches OHLCV data from Binance REST API or CSV files.

Supports:
  - Binance REST klines (default — no API key required)
  - Local CSV  (columns: timestamp/open/high/low/close/volume)
  - HTTP CSV URL download
"""
from __future__ import annotations
import io
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import httpx
except ImportError:  # fallback to stdlib urllib when httpx isn't installed
    httpx = None

logger = logging.getLogger("backtest.loader")

_CACHE_DIR = Path(__file__).parent.parent.parent / "charts" / "backtest_cache"
_BINANCE_REST = "https://api.binance.com/api/v3/klines"
_BINANCE_FAPI_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"
DEFAULT_CACHE_TTL_SEC = 300  # 5 minutes


def _http_get_json(url: str, params: Optional[dict] = None, timeout: int = 30):
    if httpx is not None:
        with httpx.Client(timeout=timeout) as client:
            r = client.get(url, params=params)
            r.raise_for_status()
            return r.json()
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    req = urllib.request.Request(full_url, headers={"User-Agent": "QuantTrader/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_get_text(url: str, timeout: int = 60) -> str:
    if httpx is not None:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            r = client.get(url)
            r.raise_for_status()
            return r.text
    req = urllib.request.Request(url, headers={"User-Agent": "QuantTrader/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")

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
        df = pd.read_csv(io.StringIO(_http_get_text(path_or_url, timeout=60)))
    else:
        logger.info(f"[loader] Reading CSV {path_or_url}")
        df = pd.read_csv(path_or_url)

    return _normalise_df(df)


def load_binance(
    symbol:        str = "BTCUSDT",
    tf:            str = "15m",
    limit:         int = 1000,
    use_cache:     bool = True,
    end_time_ms:   Optional[int] = None,
    cache_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Download klines from Binance REST API.
    Returns a DataFrame indexed by UTC open-time with OHLCV columns.
    """
    cache = _cache_path(symbol, tf, limit)
    if use_cache and not force_refresh and end_time_ms is None and cache.exists():
        age_sec = time.time() - cache.stat().st_mtime
        if age_sec <= cache_ttl_sec:
            logger.info(f"[loader] Cache hit ({age_sec:.0f}s old): {cache.name}")
            df = pd.read_parquet(cache)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df
        logger.info(f"[loader] Cache expired ({age_sec:.0f}s > {cache_ttl_sec}s): refreshing {cache.name}")

    logger.info(f"[loader] Fetching {limit} × {tf} klines for {symbol} from Binance…")
    params: dict = {"symbol": symbol, "interval": tf, "limit": min(limit, 1000)}
    if end_time_ms:
        params["endTime"] = end_time_ms

    all_rows: list = []
    fetched = 0
    while fetched < limit:
        batch = min(1000, limit - fetched)
        params["limit"] = batch
        rows = _http_get_json(_BINANCE_REST, params=params, timeout=30)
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
    df = df[["open_time", "open", "high", "low", "close", "volume", "taker_buy_base"]].copy()
    df.rename(columns={"open_time": "timestamp"}, inplace=True)
    df = _normalise_df(df)
    if len(df) > limit:
        df = df.iloc[-limit:]

    if end_time_ms is None:
        _ensure_cache_dir()
        df.to_parquet(cache)
        logger.info(f"[loader] Cached {len(df)} bars → {cache.name}")
    return df


def load_binance_funding(
    symbol:        str = "BTCUSDT",
    start_ms:      int = 0,
    end_ms:        int = 0,
    use_cache:     bool = True,
    cache_ttl_sec: int = DEFAULT_CACHE_TTL_SEC,
    force_refresh: bool = False,
) -> pd.Series:
    """
    Fetch Binance Futures settled funding rate history (public, no API key).
    Gracefully returns an empty Series if unavailable for the symbol.
    """
    cache = _CACHE_DIR / f"{symbol}_funding.parquet"
    if use_cache and not force_refresh and cache.exists():
        age_sec = time.time() - cache.stat().st_mtime
        if age_sec <= cache_ttl_sec:
            try:
                cdf = pd.read_parquet(cache)
                if not cdf.empty and "fundingRate" in cdf.columns:
                    s = cdf["fundingRate"]
                    if start_ms <= 0 or int(s.index[0].timestamp() * 1000) <= start_ms + 86_400_000:
                        return s
            except Exception:
                pass

    rows_all: list = []
    cur = start_ms
    try:
        while cur < end_ms or (start_ms == 0 and not rows_all):
            params: dict = {"symbol": symbol, "limit": 1000}
            if cur > 0:
                params["startTime"] = cur
            if end_ms > 0:
                params["endTime"] = end_ms
            rows = _http_get_json(_BINANCE_FAPI_FUNDING, params=params, timeout=15)
            if not rows:
                break
            rows_all.extend(rows)
            nxt = int(rows[-1]["fundingTime"]) + 1
            if nxt <= cur or len(rows) < 1000 or end_ms == 0:
                break
            cur = nxt
    except Exception as e:
        logger.warning(f"[loader] Funding fetch skipped for {symbol}: {e}")
        return pd.Series(dtype=float)

    if not rows_all:
        return pd.Series(dtype=float)

    idx = pd.to_datetime([int(r["fundingTime"]) for r in rows_all], unit="ms", utc=True)
    s = pd.Series([float(r["fundingRate"]) for r in rows_all], index=idx, name="fundingRate")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    try:
        _ensure_cache_dir()
        s.to_frame().to_parquet(cache)
    except Exception:
        pass
    return s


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

    for col in ("open", "high", "low", "close", "volume", "taker_buy_base"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.sort_index(inplace=True)
    df = df[~df.index.duplicated(keep="last")]
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    df.index.name = "time"
    return df
