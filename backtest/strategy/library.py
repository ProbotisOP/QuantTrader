"""
Strategy library.

Four entries, chosen to span opposite hypotheses rather than to be a menu of
popular indicators. Each one exists to answer a question:

``vol_expansion``   Does momentum follow a volatility spike? (the incumbent —
                    already measured as having no edge, kept as the control)
``bb_fade``         Does price revert after stretching outside a band? The
                    opposite hypothesis to the incumbent. Structurally a
                    high-win-rate shape: small target, wider stop.
``rsi2_pullback``   Does a deep short-term oversold reading inside a longer
                    uptrend bounce? The classic high-win-rate mean-reversion
                    setup, long-biased by construction.
``donchian_break``  Does a channel breakout continue? A trend-following control
                    with an expected LOW win rate and high payoff — included so
                    the comparison is not stacked toward mean reversion.

Every one is direction-symmetric where that makes sense, reads only closed bars,
and emits a signal attributed to the bar that produced it. None of them chooses
its own fill price, stop size, or position size.

A note on win rate, because it is the stated target: mean-reversion shapes
(``bb_fade``, ``rsi2_pullback``) win often and lose big; breakout shapes
(``donchian_break``) lose often and win big. Comparing their win rates alone is
meaningless, so every result below is reported with expectancy and a t-statistic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest.strategy import features as F
from backtest.strategy.base import BaseStrategy, StrategySignal, register


_EPOCH = pd.Timestamp(0, tz="UTC")
_ONE_SECOND = pd.Timedelta(seconds=1)


def _epoch_seconds(index) -> pd.Index:
    """
    Unix seconds for a bar index, whatever resolution pandas stored it in.

    ``index.astype("int64") // 1_000_000_000`` was wrong: the integer is in the
    index's own unit, which is ``ms`` for a Binance-sourced index, ``s`` from the
    candle feed and ``us`` from ``date_range`` under pandas 3, so the divide only
    produced seconds for nanosecond indexes and otherwise scaled every
    ``signal_ts`` down by a factor of 10**3 to 10**6. Duplicated from the root
    ``timeutils`` module on purpose: nothing else in ``backtest`` imports from
    outside the package.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return (idx - _EPOCH) // _ONE_SECOND


def _arrays(df: pd.DataFrame):
    return (
        df["open"].to_numpy(dtype=float),
        df["high"].to_numpy(dtype=float),
        df["low"].to_numpy(dtype=float),
        df["close"].to_numpy(dtype=float),
        _epoch_seconds(df.index).to_numpy(),
    )


@dataclass
class VolExpansion(BaseStrategy):
    """
    The incumbent, ported onto the Strategy interface.

    Enter when smoothed normalised volatility crosses above the average of its
    own rolling peaks, in the direction of the bar and of the trend EMA.
    """

    name: str = "vol_expansion"
    version: str = "2.1"
    smooth_period: int = 10
    peak_lookback: int = 14
    avg_period: int = 7
    trend_period: int = 50

    def generate(self, df, *, last_bar_closed: bool = False) -> list[StrategySignal]:
        if df is None or len(df) < 3:
            return []
        _o, _h, _l, close, ts = _arrays(df)
        n = len(close)

        deriv = np.r_[np.nan, np.diff(close)]
        norm_vol = np.r_[np.nan, np.abs(deriv[1:]) / close[:-1] * 100.0]
        vol_s = F.ema(norm_vol, self.smooth_period)
        peaks = pd.Series(vol_s).rolling(self.peak_lookback, min_periods=1).max()
        avg_peak = F.ema(peaks.to_numpy(), self.avg_period)
        trend = F.ema(close, self.trend_period)

        fired = F.crossover(vol_s, avg_peak)
        last = self.last_closed_index(n, last_bar_closed)
        out: list[StrategySignal] = []
        for i in range(1, last + 1):
            if not fired[i] or np.isnan(trend[i]) or np.isnan(deriv[i]):
                continue
            if deriv[i] > 0 and close[i] > trend[i]:
                action = "BUY"
            elif deriv[i] < 0 and close[i] < trend[i]:
                action = "SELL"
            else:
                continue
            out.append(StrategySignal(
                signal_ts=int(ts[i]), action=action, regime="expansion",
                strength=float(vol_s[i] - avg_peak[i]), label=f"VOLEXP_{action}",
            ))
        return out


@dataclass
class BollingerFade(BaseStrategy):
    """
    Fade a stretch outside the Bollinger band, only with the longer trend.

    Hypothesis: on 15m crypto, a close beyond the band is more often an
    overreaction than the start of a move. This is the direct inverse of the
    incumbent's premise.

    Conditions for a BUY:
      * ``%B <= entry_pctb``      close is at or below the lower band
      * ``close > EMA(trend)``    the longer trend is still up, so this is a
                                  pullback rather than a collapse
      * ``atr_pct >= min_atr_pct`` there is enough range for the target to clear
                                  costs; fading a dead-quiet market pays fees to
                                  capture noise

    SELL is the mirror. The trend filter is what stops this from being "buy
    everything that falls", which is how mean reversion dies in a downtrend.
    """

    name: str = "bb_fade"
    version: str = "1.0"
    bb_length: int = 20
    bb_mult: float = 2.0
    trend_period: int = 200
    entry_pctb: float = 0.0        # <=0 means at or beyond the band
    min_atr_pct: float = 0.25
    atr_length: int = 14
    require_trend: bool = True

    def generate(self, df, *, last_bar_closed: bool = False) -> list[StrategySignal]:
        if df is None or len(df) < 3:
            return []
        _o, high, low, close, ts = _arrays(df)
        n = len(close)

        pctb = F.bollinger_pctb(close, self.bb_length, self.bb_mult)
        trend = F.ema(close, self.trend_period)
        ap = F.atr_pct(high, low, close, self.atr_length)

        last = self.last_closed_index(n, last_bar_closed)
        out: list[StrategySignal] = []
        for i in range(1, last + 1):
            if np.isnan(pctb[i]) or np.isnan(ap[i]) or ap[i] < self.min_atr_pct:
                continue
            if self.require_trend and np.isnan(trend[i]):
                continue
            up = (not self.require_trend) or close[i] > trend[i]
            down = (not self.require_trend) or close[i] < trend[i]

            if pctb[i] <= self.entry_pctb and up:
                action, regime = "BUY", "oversold_pullback"
            elif pctb[i] >= (1.0 - self.entry_pctb) and down:
                action, regime = "SELL", "overbought_pullback"
            else:
                continue
            out.append(StrategySignal(
                signal_ts=int(ts[i]), action=action, regime=regime,
                strength=float(abs(pctb[i] - 0.5)), label=f"BBFADE_{action}",
            ))
        return out


@dataclass
class Rsi2Pullback(BaseStrategy):
    """
    Deep short-term oversold inside a longer uptrend.

    Hypothesis: a 2-period RSI below ~5 marks short-term exhaustion, and inside an
    uptrend the bounce is more likely than the continuation. Long-biased, since
    the same setup short in crypto fights a structurally positive drift.

    ``allow_shorts`` exists so the asymmetry is a measured choice rather than an
    assumption baked into the code.
    """

    name: str = "rsi2_pullback"
    version: str = "1.0"
    rsi_length: int = 2
    oversold: float = 5.0
    overbought: float = 95.0
    trend_period: int = 200
    min_atr_pct: float = 0.20
    atr_length: int = 14
    allow_shorts: bool = False
    cooldown_bars: int = 4

    def generate(self, df, *, last_bar_closed: bool = False) -> list[StrategySignal]:
        if df is None or len(df) < 3:
            return []
        _o, high, low, close, ts = _arrays(df)
        n = len(close)

        r = F.rsi(close, self.rsi_length)
        trend = F.ema(close, self.trend_period)
        ap = F.atr_pct(high, low, close, self.atr_length)

        last = self.last_closed_index(n, last_bar_closed)
        out: list[StrategySignal] = []
        last_fired = -10**9
        for i in range(1, last + 1):
            if i - last_fired < self.cooldown_bars:
                continue
            if np.isnan(r[i]) or np.isnan(trend[i]) or np.isnan(ap[i]):
                continue
            if ap[i] < self.min_atr_pct:
                continue

            if r[i] <= self.oversold and close[i] > trend[i]:
                action, regime = "BUY", "uptrend_oversold"
            elif self.allow_shorts and r[i] >= self.overbought and close[i] < trend[i]:
                action, regime = "SELL", "downtrend_overbought"
            else:
                continue
            last_fired = i
            out.append(StrategySignal(
                signal_ts=int(ts[i]), action=action, regime=regime,
                strength=float(abs(50.0 - r[i])), label=f"RSI2_{action}",
            ))
        return out


@dataclass
class DonchianBreakout(BaseStrategy):
    """
    Channel breakout with a trend and strength gate — the low-win-rate control.

    Included so the comparison is not rigged toward mean reversion. If the
    mean-reversion entries only look better because they win more often while
    earning less per trade, this is what exposes it.

    The channel excludes the current bar (see ``features.donchian``), and ADX
    gates out breakouts that happen inside a range, which is where breakout
    systems bleed.
    """

    name: str = "donchian_break"
    version: str = "1.0"
    channel: int = 20
    trend_period: int = 100
    adx_length: int = 14
    min_adx: float = 20.0
    allow_shorts: bool = True

    def generate(self, df, *, last_bar_closed: bool = False) -> list[StrategySignal]:
        if df is None or len(df) < 3:
            return []
        _o, high, low, close, ts = _arrays(df)
        n = len(close)

        upper, lower, _mid = F.donchian(high, low, self.channel)
        trend = F.ema(close, self.trend_period)
        adx_v, _p, _m = F.adx(high, low, close, self.adx_length)

        last = self.last_closed_index(n, last_bar_closed)
        out: list[StrategySignal] = []
        for i in range(1, last + 1):
            if np.isnan(upper[i]) or np.isnan(trend[i]) or np.isnan(adx_v[i]):
                continue
            if adx_v[i] < self.min_adx:
                continue
            if close[i] > upper[i] and close[i] > trend[i]:
                action, regime = "BUY", "breakout_up"
            elif self.allow_shorts and close[i] < lower[i] and close[i] < trend[i]:
                action, regime = "SELL", "breakout_down"
            else:
                continue
            out.append(StrategySignal(
                signal_ts=int(ts[i]), action=action, regime=regime,
                strength=float(adx_v[i]), label=f"DONCH_{action}",
            ))
        return out


# ── Registry wiring ───────────────────────────────────────────────────────────

register("vol_expansion")(VolExpansion)
register("bb_fade")(BollingerFade)
register("rsi2_pullback")(Rsi2Pullback)
register("donchian_break")(DonchianBreakout)
