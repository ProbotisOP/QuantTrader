"""
Timestamp conversions shared by the live app.

One function, because the obvious way to write it is wrong.

``DatetimeIndex.astype("int64")`` returns the index in *its own* resolution, and
the resolution depends on how the index was built:

    pd.to_datetime(x, unit="ms")   -> datetime64[ms]   (data/historical.py)
    pd.to_datetime(x, unit="s")    -> datetime64[s]    (backtest/data/feed.py)
    pd.date_range(...)             -> datetime64[us]   (tests, pandas 3)
    pd.to_datetime("2026-01-01")   -> datetime64[us]   (loader, string input)

So ``index.astype("int64") // 1_000_000_000`` yields unix seconds only when the
index happens to be nanosecond-resolution. Under pandas 2 it always was, because
every datetime was coerced to ns. Under pandas 3 resolution is preserved, and the
divide silently returns a number that is 10**3 to 10**9 times too small: the 4h
index built from Binance millisecond epochs produced signal timestamps of
``1787`` instead of ``1787313600``, so the startup replay matched no bar open and
produced zero trades, and every ts-keyed lookup, de-duplication watermark and
chart series was wrong in the same direction.

Subtracting the epoch and dividing by a one-second Timedelta asks pandas for the
arithmetic instead of assuming the storage unit, so it is correct on both major
versions and for every index the app builds.
"""
from __future__ import annotations

import pandas as pd

_EPOCH = pd.Timestamp(0, tz="UTC")
_ONE_SECOND = pd.Timedelta(seconds=1)


def epoch_seconds(index) -> pd.Index:
    """
    Unix seconds for a DatetimeIndex, whatever resolution it is stored in.

    A tz-naive index is read as UTC, which is what every loader in this project
    already forces with ``utc=True``.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return (idx - _EPOCH) // _ONE_SECOND
