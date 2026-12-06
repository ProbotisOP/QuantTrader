"""
Confluence & Risk-Protection Layer
──────────────────────────────────
Strictly causal multi-signal confluence built from free exchange data:
  1. Higher-Timeframe (HTF) Trend Regime  — closed HTF bars only (shifted +1 HTF bar, zero lookahead)
  2. Taker Order-Flow Ratio (CVD proxy)   — EMA3(taker_buy_base / volume)
  3. Perpetual Funding Rate               — Binance Futures settled funding rate

Outputs:
  - Hard regime gate (optional HTF trend filter & extreme funding crowding veto)
  - Conviction sizing multiplier (0.70x .. 1.45x of base risk budget)
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

from agents.volatility_derivative import _ema


HTF_MAP: dict[str, tuple[Optional[str], int]] = {
    "1m":  ("1h",  3600),
    "3m":  ("1h",  3600),
    "5m":  ("1h",  3600),
    "15m": ("4h",  14400),
    "30m": ("4h",  14400),
    "1h":  ("4h",  14400),
    "2h":  ("4h",  14400),
    "4h":  ("1d",  86400),
    "1d":  (None,  0),
}


def get_htf_spec(timeframe: str) -> tuple[Optional[str], int]:
    """Return (htf_timeframe, htf_bar_seconds) for a base timeframe."""
    return HTF_MAP.get(timeframe, ("4h", 14400))


def compute_htf_trend_series(
    htf_df:       Optional[pd.DataFrame],
    target_index: pd.DatetimeIndex,
    htf_seconds:  int = 14400,
    ema_period:   int = 50,
) -> np.ndarray:
    """
    Compute strictly causal HTF trend (+1 up, -1 down, 0 neutral/unknown) aligned to target_index.
    Each HTF bar's close is timestamped at open_time + htf_seconds so base-TF bars
    never see an unclosed HTF bar (zero lookahead).
    """
    n = len(target_index)
    if htf_df is None or htf_df.empty or htf_seconds <= 0 or n == 0:
        return np.zeros(n, dtype=int)

    close_htf = htf_df["close"].values.astype(float)
    ema_htf   = _ema(close_htf, ema_period)
    trend_htf = np.where(
        np.isnan(ema_htf), 0,
        np.where(close_htf > ema_htf, 1, np.where(close_htf < ema_htf, -1, 0)),
    )
    closed_idx = pd.to_datetime(htf_df.index, utc=True) + pd.Timedelta(seconds=htf_seconds)
    s = pd.Series(trend_htf, index=closed_idx)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    aligned = s.reindex(pd.to_datetime(target_index, utc=True), method="ffill").fillna(0)
    return aligned.to_numpy(dtype=int)


def compute_taker_ratio(volume: np.ndarray, taker_buy_base: np.ndarray, smooth: int = 3) -> np.ndarray:
    """Smoothed aggressive buyer share (0..1; 0.5 when unavailable)."""
    vol = np.asarray(volume, dtype=float)
    tb  = np.asarray(taker_buy_base, dtype=float)
    has_data = (vol > 0) & (tb > 0) & (tb <= vol * 1.001)
    raw = np.where(has_data, np.clip(tb / np.where(vol > 0, vol, 1.0), 0.0, 1.0), 0.5)
    ema_r = _ema(raw, smooth)
    return np.where(np.isnan(ema_r), raw, ema_r)


def align_funding_series(
    funding:      Optional[pd.Series],
    target_index: pd.DatetimeIndex,
) -> np.ndarray:
    """Causally forward-fill settled perpetual funding rates onto target_index."""
    n = len(target_index)
    if funding is None or funding.empty or n == 0:
        return np.zeros(n, dtype=float)
    s = funding.copy()
    s.index = pd.to_datetime(s.index, utc=True)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    aligned = s.reindex(pd.to_datetime(target_index, utc=True), method="ffill").fillna(0.0)
    return aligned.to_numpy(dtype=float)


def evaluate_confluence(
    direction:             str,
    htf_trend:             int,
    taker_buy_ratio:       float,
    funding_rate:          float,
    use_htf_filter:        bool = True,
    use_conviction_sizing: bool = True,
    use_funding_guard:     bool = False,
) -> tuple[bool, float, int]:
    """
    Evaluate confluence gates & sizing multiplier for a candidate signal.
    Returns (allowed, size_multiplier, conviction_score_0_to_3).
    """
    is_buy = direction == "BUY"

    # 1. Higher-timeframe regime gate (skip entries fighting the closed HTF trend)
    if use_htf_filter and htf_trend != 0:
        if is_buy and htf_trend < 0:
            return False, 0.0, 0
        if not is_buy and htf_trend > 0:
            return False, 0.0, 0

    # 2. Optional extreme perpetual funding crowding veto (>0.03% per 8h)
    if use_funding_guard:
        if is_buy and funding_rate > 0.0003:
            return False, 0.0, 0
        if not is_buy and funding_rate < -0.0003:
            return False, 0.0, 0

    # 3. 3-factor confluence score (taker flow + HTF trend + non-crowded funding)
    score = 0
    if (is_buy and taker_buy_ratio > 0.52) or (not is_buy and taker_buy_ratio < 0.48):
        score += 1
    if (is_buy and htf_trend > 0) or (not is_buy and htf_trend < 0):
        score += 1
    if (is_buy and funding_rate <= 0.0001) or (not is_buy and funding_rate >= -0.0001):
        score += 1

    size_mult = round(0.70 + 0.25 * score, 2) if use_conviction_sizing else 1.0
    return True, size_mult, score
