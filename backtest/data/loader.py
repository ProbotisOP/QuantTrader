"""
Data Loader — fetches OHLCV data from Binance REST API or CSV files.

Supports:
  - Binance REST klines (default — no API key required)
  - Local CSV  (columns: timestamp/open/high/low/close/volume)
  - HTTP CSV URL download, off by default — see ``load_csv``

Guarantees on everything returned by this module:
  * index is a unique, sorted, UTC DatetimeIndex
  * the still-forming final bar is dropped, so no caller can signal on a
    partial candle
  * OHLC relationships are validated and violating rows are dropped
  * gaps are detected and reported rather than silently interpolated
"""
from __future__ import annotations
import io
import logging
import os
import time
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd

logger = logging.getLogger("backtest.loader")

_CACHE_DIR = Path(__file__).parent.parent.parent / "charts" / "backtest_cache"
_BINANCE_REST = "https://api.binance.com/api/v3/klines"

# Cached klines go stale. The old loader had no TTL and a cache key of
# (symbol, tf, limit) only, so every backtest silently replayed whatever was on
# disk — in this repo, data committed months earlier.
_CACHE_TTL_SECONDS = 6 * 3600

# Remote CSV fetching is an SSRF primitive: an unauthenticated caller could aim
# it at cloud metadata endpoints or internal services. Opt in explicitly.
_ALLOW_REMOTE_CSV = os.getenv("QT_ALLOW_REMOTE_CSV", "").lower() in ("1", "true", "yes")
# Likewise, reading arbitrary local paths lets a caller exfiltrate files through
# pandas parse errors. Restrict to a data directory unless overridden.
_CSV_ROOT = Path(os.getenv("QT_CSV_ROOT", str(Path(__file__).parent.parent.parent / "data_csv"))).resolve()

_TF_MS: dict[str, int] = {
    "1m":  60_000,
    "3m":  180_000,
    "5m":  300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h":  3_600_000,
    "2h":  7_200_000,
    "4h":  14_400_000,
    "6h":  21_600_000,
    "12h": 43_200_000,
    "1d":  86_400_000,
}


class DataQualityError(ValueError):
    """Raised when loaded candles cannot be trusted for a backtest."""


def _ensure_cache_dir() -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(symbol: str, tf: str, limit: int, end_time_ms: Optional[int] = None) -> Path:
    """Cache key includes end_time — omitting it returned the wrong window."""
    suffix = f"_{end_time_ms}" if end_time_ms else ""
    return _CACHE_DIR / f"{symbol}_{tf}_{limit}{suffix}.parquet"


def _cache_is_fresh(path: Path, ttl: int = _CACHE_TTL_SECONDS) -> bool:
    try:
        return (time.time() - path.stat().st_mtime) < ttl
    except OSError:
        return False


def load_csv(path_or_url: str) -> pd.DataFrame:
    """
    Load OHLCV data from a local CSV under ``QT_CSV_ROOT``, or an HTTP URL when
    ``QT_ALLOW_REMOTE_CSV`` is set.

    Expected columns (case-insensitive):
        timestamp | open | high | low | close | volume
    Timestamp may be unix ms, unix s, or ISO datetime string.

    Both paths are restricted on purpose. This function is reachable from an
    unauthenticated POST body (``data_source="csv"``), which made it an SSRF
    and arbitrary-file-read primitive: ``csv_url`` could name an internal
    service, a cloud metadata endpoint, or any file the server process could
    open, with the contents surfacing through pandas parse errors.
    """
    if path_or_url.startswith(("http://", "https://")):
        if not _ALLOW_REMOTE_CSV:
            raise PermissionError(
                "remote CSV fetching is disabled; set QT_ALLOW_REMOTE_CSV=1 to enable"
            )
        logger.info("[loader] Downloading CSV from %s...", path_or_url[:80])
        with httpx.Client(timeout=60, follow_redirects=False) as client:
            r = client.get(path_or_url)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
        return _normalise_df(df)

    resolved = Path(path_or_url).resolve()
    try:
        inside = resolved.is_relative_to(_CSV_ROOT)
    except AttributeError:                      # Python < 3.9 fallback
        inside = str(resolved).startswith(str(_CSV_ROOT))
    if not inside:
        raise PermissionError(
            f"CSV path must be inside {_CSV_ROOT}; set QT_CSV_ROOT to change this"
        )
    logger.info("[loader] Reading CSV %s", resolved)
    return _normalise_df(pd.read_csv(resolved))


def load_binance(
    symbol: str = "BTCUSDT",
    tf: str = "15m",
    limit: int = 1000,
    use_cache: bool = True,
    end_time_ms: Optional[int] = None,
    max_limit: int = 200_000,
) -> pd.DataFrame:
    """
    Download klines from Binance REST, newest-first, paging backwards.

    Returns a DataFrame indexed by unique sorted UTC open-time with OHLCV
    columns and the still-forming final bar removed.
    """
    if tf not in _TF_MS:
        raise ValueError(f"unsupported timeframe {tf!r}; expected one of {sorted(_TF_MS)}")
    limit = max(1, min(int(limit), max_limit))

    cache = _cache_path(symbol, tf, limit, end_time_ms)
    if use_cache and cache.exists() and _cache_is_fresh(cache):
        logger.info("[loader] Cache hit (fresh): %s", cache.name)
        return pd.read_parquet(cache)
    if use_cache and cache.exists():
        logger.info("[loader] Cache stale, refetching: %s", cache.name)

    logger.info("[loader] Fetching %d x %s klines for %s from Binance...", limit, tf, symbol)
    all_rows: list = []
    end = end_time_ms
    with httpx.Client(timeout=30) as client:
        while len(all_rows) < limit:
            batch = min(1000, limit - len(all_rows))
            params: dict = {"symbol": symbol, "interval": tf, "limit": batch}
            if end:
                params["endTime"] = end
            rows = _get_klines(client, params)
            if not rows:
                break
            all_rows = rows + all_rows       # keep chronological order while paging back
            end = int(rows[0][0]) - 1
            if len(rows) < batch:
                break

    if not all_rows:
        raise DataQualityError(f"[loader] No data returned for {symbol} {tf}")

    df = pd.DataFrame(all_rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    df = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
    df.rename(columns={"open_time": "timestamp"}, inplace=True)
    df = _normalise_df(df)
    df = drop_forming_bar(df, tf)
    report_gaps(df, tf)

    _ensure_cache_dir()
    df.to_parquet(cache)
    logger.info("[loader] Cached %d bars -> %s", len(df), cache.name)
    return df


def _get_klines(client: httpx.Client, params: dict, attempts: int = 5) -> list:
    """
    One klines call with backoff on 429/418 (rate limit / IP ban) and 5xx.

    Previously any 429 raised straight out of a backtest run, and hammering the
    endpoint in a loop is how an IP gets temporarily banned.
    """
    delay = 1.0
    last_exc: Optional[Exception] = None
    for _ in range(attempts):
        try:
            r = client.get(_BINANCE_REST, params=params)
            if r.status_code in (429, 418):
                wait = float(r.headers.get("Retry-After", delay))
                logger.warning("[loader] rate limited (%s), sleeping %.1fs", r.status_code, wait)
                time.sleep(wait)
                delay = min(delay * 2, 60.0)
                continue
            if r.status_code >= 500:
                logger.warning("[loader] Binance %s, retrying in %.1fs", r.status_code, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            r.raise_for_status()
            return r.json()
        except httpx.RequestError as exc:
            last_exc = exc
            logger.warning("[loader] request error %s, retrying in %.1fs", exc, delay)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    raise DataQualityError(f"[loader] giving up on Binance klines: {last_exc}")


def drop_forming_bar(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """
    Remove the final bar when it has not finished yet.

    Binance returns the in-progress candle as the last kline. Leaving it in lets
    a strategy signal on a bar whose high/low/close can still change, which is
    exactly how a signal appears and then disappears.
    """
    if df.empty or tf not in _TF_MS:
        return df
    step = pd.Timedelta(milliseconds=_TF_MS[tf])
    now = pd.Timestamp.now(tz="UTC")
    if df.index[-1] + step > now:
        logger.info("[loader] dropping still-forming bar at %s", df.index[-1])
        return df.iloc[:-1]
    return df


def report_gaps(df: pd.DataFrame, tf: str) -> dict:
    """Detect missing bars. Reported, never interpolated — inventing candles
    would fabricate the price action a strategy is measured against."""
    if df.empty or tf not in _TF_MS or len(df) < 2:
        return {"gaps": 0, "missing_bars": 0}
    step = pd.Timedelta(milliseconds=_TF_MS[tf])
    deltas = df.index.to_series().diff().dropna()
    bad = deltas[deltas != step]
    missing = int(((bad / step) - 1).clip(lower=0).sum())
    if len(bad):
        logger.warning(
            "[loader] %d gap(s) in %s data, ~%d missing bars (largest %s)",
            len(bad), tf, missing, bad.max(),
        )
    return {"gaps": int(len(bad)), "missing_bars": missing}


def load_from_store(store, tf: str = "15m") -> pd.DataFrame:
    """Pull data from the live DataStore (in-memory)."""
    return store.get_candles(tf)


def _normalise_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise column names, parse the timestamp, sort, de-duplicate, and
    validate OHLC relationships.

    De-duplication and OHLC validation were both missing. A duplicated bar is
    replayed twice by the backtester, and a row where high < low silently
    produces impossible fills.
    """
    df = df.copy()
    df.columns = [str(c).lower().strip() for c in df.columns]

    ts_col = next(
        (c for c in df.columns if c in ("timestamp", "time", "date", "datetime", "open_time")),
        None,
    )
    if ts_col is None:
        raise DataQualityError(
            f"[loader] Cannot find timestamp column. Got: {list(df.columns)}"
        )

    ts = df[ts_col]
    if pd.api.types.is_datetime64_any_dtype(ts):
        idx = pd.to_datetime(ts, utc=True)
    elif pd.api.types.is_numeric_dtype(ts):
        # Heuristic on magnitude: ms epochs are ~1e12, seconds ~1e9.
        idx = pd.to_datetime(ts, unit="ms" if float(ts.iloc[0]) > 1e11 else "s", utc=True)
    else:
        idx = pd.to_datetime(ts, utc=True)
    df.index = idx
    df.drop(columns=[ts_col], inplace=True)

    for col in ("open", "high", "low", "close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise DataQualityError(f"[loader] missing required columns: {missing}")

    df.sort_index(inplace=True)

    before = len(df)
    df = df[~df.index.duplicated(keep="last")]
    if len(df) != before:
        logger.warning("[loader] dropped %d duplicate timestamp(s)", before - len(df))

    before = len(df)
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    if len(df) != before:
        logger.warning("[loader] dropped %d row(s) with NaN OHLC", before - len(df))

    bad = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"]) | (df["high"] < df["close"])
        | (df["low"] > df["open"]) | (df["low"] > df["close"])
        | (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    )
    if bad.any():
        logger.warning("[loader] dropped %d row(s) violating OHLC bounds", int(bad.sum()))
        df = df[~bad]

    if df.empty:
        raise DataQualityError("[loader] no valid rows left after validation")

    df.index.name = "time"
    return df
