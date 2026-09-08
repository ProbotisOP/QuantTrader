"""
Data integrity at the loader boundary: ordering, duplicates, OHLC validity,
the still-forming bar, gap reporting, and the SSRF / arbitrary-file-read guards.

Every test here is offline. Network fetching is exercised separately and marked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.data import loader
from backtest.data.loader import (
    DataQualityError, _normalise_df, drop_forming_bar, report_gaps,
)
from timeutils import epoch_seconds


def _raw(n=10, start="2026-01-01", freq="15min"):
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({
        "timestamp": (epoch_seconds(idx) * 1000).astype("int64"),  # ms
        "open": np.linspace(100, 110, n),
        "high": np.linspace(101, 111, n),
        "low": np.linspace(99, 109, n),
        "close": np.linspace(100.5, 110.5, n),
        "volume": np.ones(n),
    })


# ── Ordering and uniqueness ───────────────────────────────────────────────────

def test_out_of_order_rows_are_sorted():
    df = _raw(10).sample(frac=1.0, random_state=1)
    out = _normalise_df(df)
    assert out.index.is_monotonic_increasing


def test_duplicate_timestamps_are_collapsed():
    df = pd.concat([_raw(5), _raw(5)], ignore_index=True)
    out = _normalise_df(df)
    assert len(out) == 5
    assert out.index.is_unique


def test_duplicate_keeps_the_last_observation():
    df = _raw(3)
    dup = df.iloc[[2]].copy()
    dup["close"] = 999.0
    dup["high"] = 1000.0
    out = _normalise_df(pd.concat([df, dup], ignore_index=True))
    assert out["close"].iloc[-1] == pytest.approx(999.0)


# ── Timestamp parsing ─────────────────────────────────────────────────────────

def test_millisecond_and_second_epochs_both_parse():
    ms = _normalise_df(_raw(5))
    sec = _raw(5)
    sec["timestamp"] = (sec["timestamp"] // 1000).astype("int64")
    assert list(ms.index) == list(_normalise_df(sec).index)


def test_iso_strings_parse():
    df = _raw(5)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).astype(str)
    assert _normalise_df(df).index.tz is not None


def test_index_is_always_utc():
    assert str(_normalise_df(_raw(5)).index.tz) == "UTC"


def test_missing_timestamp_column_raises():
    df = _raw(5).drop(columns=["timestamp"])
    with pytest.raises(DataQualityError):
        _normalise_df(df)


def test_missing_price_column_raises():
    df = _raw(5).drop(columns=["close"])
    with pytest.raises(DataQualityError):
        _normalise_df(df)


# ── OHLC validity ─────────────────────────────────────────────────────────────

def test_rows_where_high_is_below_low_are_dropped():
    df = _raw(6)
    df.loc[3, "high"] = 1.0
    df.loc[3, "low"] = 500.0
    out = _normalise_df(df)
    assert len(out) == 5


@pytest.mark.parametrize("col,value", [("open", 1e9), ("close", 1e9)])
def test_rows_where_price_escapes_the_bar_range_are_dropped(col, value):
    df = _raw(6)
    df.loc[2, col] = value
    assert len(_normalise_df(df)) == 5


def test_non_positive_prices_are_dropped():
    df = _raw(6)
    df.loc[4, "low"] = -5.0
    df.loc[4, "open"] = 0.0
    assert len(_normalise_df(df)) == 5


def test_nan_prices_are_dropped():
    df = _raw(6)
    df.loc[1, "close"] = np.nan
    assert len(_normalise_df(df)) == 5


def test_all_invalid_rows_raises_rather_than_returning_empty():
    df = _raw(3)
    df["high"] = -1.0
    with pytest.raises(DataQualityError):
        _normalise_df(df)


# ── The still-forming bar ─────────────────────────────────────────────────────

def test_forming_bar_is_dropped():
    """Binance returns the in-progress candle last; signalling on it repaints."""
    now = pd.Timestamp.now(tz="UTC").floor("15min")
    idx = pd.date_range(now - pd.Timedelta("45min"), periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
                       "volume": 1.0}, index=idx)
    out = drop_forming_bar(df, "15m")
    assert len(out) == 3
    assert out.index[-1] == idx[-2]


def test_completed_final_bar_is_kept():
    idx = pd.date_range("2026-01-01", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5,
                       "volume": 1.0}, index=idx)
    assert len(drop_forming_bar(df, "15m")) == 4


def test_drop_forming_bar_tolerates_empty_and_unknown_timeframe():
    assert drop_forming_bar(pd.DataFrame(), "15m").empty
    idx = pd.date_range("2026-01-01", periods=3, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": 1.0}, index=idx)
    assert len(drop_forming_bar(df, "nope")) == 3


# ── Gaps ──────────────────────────────────────────────────────────────────────

def test_contiguous_data_reports_no_gaps():
    idx = pd.date_range("2026-01-01", periods=20, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": 1.0}, index=idx)
    assert report_gaps(df, "15m") == {"gaps": 0, "missing_bars": 0}


def test_missing_bars_are_counted_not_filled():
    idx = pd.date_range("2026-01-01", periods=20, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": 1.0}, index=idx).drop(index=[idx[5], idx[6], idx[12]])
    got = report_gaps(df, "15m")
    assert got["gaps"] == 2                 # two discontinuities
    assert got["missing_bars"] == 3         # three absent bars
    assert len(df) == 17                    # nothing was interpolated in


# ── SSRF and path traversal ───────────────────────────────────────────────────

def test_remote_csv_is_refused_unless_explicitly_enabled(monkeypatch):
    """
    load_csv is reachable from an unauthenticated request body, which made it an
    SSRF primitive against internal services and cloud metadata endpoints.
    """
    monkeypatch.setattr(loader, "_ALLOW_REMOTE_CSV", False)
    for url in ("http://169.254.169.254/latest/meta-data/",
                "http://127.0.0.1:8080/status",
                "https://example.com/prices.csv"):
        with pytest.raises(PermissionError):
            loader.load_csv(url)


def test_local_csv_outside_the_allowed_root_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "_CSV_ROOT", (tmp_path / "allowed").resolve())
    (tmp_path / "allowed").mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("timestamp,open,high,low,close,volume\n1,1,1,1,1,1\n")
    with pytest.raises(PermissionError):
        loader.load_csv(str(outside))


def test_local_csv_inside_the_allowed_root_loads(tmp_path, monkeypatch):
    root = (tmp_path / "allowed").resolve()
    root.mkdir()
    monkeypatch.setattr(loader, "_CSV_ROOT", root)
    good = root / "prices.csv"
    good.write_text(
        "timestamp,open,high,low,close,volume\n"
        "1767225600000,100,101,99,100.5,1\n"
        "1767226500000,100.5,102,100,101.5,1\n"
    )
    out = loader.load_csv(str(good))
    assert len(out) == 2
    assert out.index.is_monotonic_increasing


def test_traversal_out_of_the_allowed_root_is_refused(tmp_path, monkeypatch):
    root = (tmp_path / "allowed").resolve()
    root.mkdir()
    monkeypatch.setattr(loader, "_CSV_ROOT", root)
    with pytest.raises(PermissionError):
        loader.load_csv(str(root / ".." / "etc" / "passwd"))


# ── Cache freshness ───────────────────────────────────────────────────────────

def test_cache_key_includes_end_time():
    """Omitting it returned a different window's data under the same filename."""
    a = loader._cache_path("BTCUSDT", "15m", 1000, None)
    b = loader._cache_path("BTCUSDT", "15m", 1000, 1_700_000_000_000)
    assert a != b


def test_stale_cache_is_not_considered_fresh(tmp_path):
    import os
    import time
    p = tmp_path / "c.parquet"
    p.write_bytes(b"x")
    old = time.time() - (loader._CACHE_TTL_SECONDS + 60)
    os.utime(p, (old, old))
    assert loader._cache_is_fresh(p) is False


def test_recent_cache_is_fresh(tmp_path):
    p = tmp_path / "c.parquet"
    p.write_bytes(b"x")
    assert loader._cache_is_fresh(p) is True


def test_unsupported_timeframe_is_rejected():
    with pytest.raises(ValueError):
        loader.load_binance("BTCUSDT", "7m", 10, use_cache=False)
