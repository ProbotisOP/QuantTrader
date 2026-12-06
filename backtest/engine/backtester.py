"""
Core event-driven backtest engine + Walk-Forward Optimizer.

Flow per bar (strictly causal, O(N)):
  1. Fill pending signal from previous bar at current bar's open
  2. Check gap-aware intra-bar TP/SL on open position
  3. Check causal signal on current bar -> queue for next bar open
  4. Record mark-to-market equity snapshot
"""
from __future__ import annotations
from dataclasses import replace
import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd

from agents.confluence_layer import (
    align_funding_series,
    compute_htf_trend_series,
    compute_taker_ratio,
    evaluate_confluence,
    get_htf_spec,
)
from agents.volatility_derivative import compute_signals
from backtest.config import BacktestConfig, BacktestResult
from backtest.data.feed import CandleFeed
from backtest.engine.events import Candle, Direction
from backtest.engine.position import PositionManager
from backtest.metrics.calculator import compute_metrics

logger = logging.getLogger("backtest.engine")


def _build_confluence_arrays(
    candles:        list[Candle],
    timeframe:      str,
    htf_df:         Optional[pd.DataFrame],
    funding_series: Optional[pd.Series],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(candles)
    if n == 0:
        return np.zeros(0, dtype=int), np.full(0, 0.5), np.zeros(0, dtype=float)
    idx = pd.to_datetime([c.ts for c in candles], unit="s", utc=True)
    _, htf_sec = get_htf_spec(timeframe)
    htf_trend = compute_htf_trend_series(htf_df, idx, htf_seconds=htf_sec)
    vol_arr   = np.fromiter((c.volume for c in candles), dtype=float, count=n)
    tb_arr    = np.fromiter((c.taker_buy_base for c in candles), dtype=float, count=n)
    tbr_arr   = compute_taker_ratio(vol_arr, tb_arr, smooth=3)
    fund_arr  = align_funding_series(funding_series, idx)
    return htf_trend, tbr_arr, fund_arr


class Backtester:
    """
    Runs Volatility Derivative v3 + Confluence & Protections against a CandleFeed in O(N) time
    with strict causality (zero lookahead), anchored TP/SL, and fee/slippage modeling.
    """

    def __init__(self, config: BacktestConfig, start_trade_id: int = 1):
        self.cfg = config
        self.pos = PositionManager(
            fee_pct        = config.fee_pct,
            slippage_pct   = config.slippage_pct,
            max_leverage   = config.max_leverage,
            initial_equity = config.initial_capital,
            start_trade_id = start_trade_id,
        )
        self._pending_signal: Optional[dict] = None

    @property
    def equity(self) -> float:
        return self.pos.equity

    def run(
        self,
        feed:             CandleFeed,
        on_bar:           Optional[Callable] = None,
        start_idx:        int = 0,
        precomputed:      Optional[dict] = None,
        htf_df:           Optional[pd.DataFrame] = None,
        funding_series:   Optional[pd.Series] = None,
        confluence_cache: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> BacktestResult:
        candles: list[Candle] = feed._candles
        total = len(candles)
        if total == 0 or start_idx >= total:
            return BacktestResult(
                config  = self.cfg,
                metrics = compute_metrics([], self.cfg.initial_capital, [], timeframe=self.cfg.timeframe),
            )

        if precomputed is None:
            close_arr = np.fromiter((c.close for c in candles), dtype=float, count=total)
            open_arr  = np.fromiter((c.open  for c in candles), dtype=float, count=total)
            high_arr  = np.fromiter((c.high  for c in candles), dtype=float, count=total)
            low_arr   = np.fromiter((c.low   for c in candles), dtype=float, count=total)
            ts_list   = [c.ts for c in candles]
            precomputed = compute_signals(
                close             = close_arr,
                open_             = open_arr,
                timestamps        = ts_list,
                high              = high_arr,
                low               = low_arr,
                smooth_period     = self.cfg.smooth_period,
                use_ema           = self.cfg.use_ema,
                peak_lookback     = self.cfg.peak_lookback,
                avg_period        = self.cfg.avg_period,
                trend_period      = self.cfg.trend_period,
                tp_pct            = self.cfg.tp_pct,
                sl_pct            = self.cfg.sl_pct,
                use_atr_stops     = self.cfg.use_atr_stops,
                atr_period        = self.cfg.atr_period,
                tp_atr_mult       = self.cfg.tp_atr_mult,
                sl_atr_mult       = self.cfg.sl_atr_mult,
                use_trend_confirm = self.cfg.use_trend_confirm,
                max_climax_atr    = self.cfg.max_climax_atr,
            )

        if confluence_cache is not None:
            htf_trend_arr, tbr_arr, fund_arr = confluence_cache
        else:
            htf_trend_arr, tbr_arr, fund_arr = _build_confluence_arrays(
                candles, self.cfg.timeframe, htf_df, funding_series
            )

        signals_by_bar: dict[int, dict] = precomputed["signals_by_bar"]
        equity_curve:   list[dict] = []
        signal_markers: list[dict] = []
        candle_dicts:   list[dict] = []

        last_loss_bar = -10**9
        cur_day = -1
        day_start_equity = self.pos.equity
        protections_blocked = 0

        for idx in range(start_idx, total):
            candle = candles[idx]
            candle_dicts.append({
                "t": candle.ts, "o": candle.open, "h": candle.high,
                "l": candle.low, "c": candle.close, "v": candle.volume,
            })

            day = candle.ts // 86400
            if day != cur_day:
                cur_day = day
                day_start_equity = self.pos.equity

            # 1. Fill pending signal from previous bar at this bar's open
            closed_on_fill = None
            if self._pending_signal:
                sig = self._pending_signal
                self._pending_signal = None
                dir_ = Direction(sig["action"])

                if self.pos.open_trade and self.pos.open_trade.direction != dir_:
                    closed_on_fill = self.pos.force_close(candle.open, candle.ts, "REVERSE")
                    if closed_on_fill and (closed_on_fill.pnl or 0.0) <= 0:
                        last_loss_bar = idx

                if not self.pos.open_trade and self.pos.equity > 0:
                    size_mult = float(sig.get("size_mult", 1.0))
                    conv_score = int(sig.get("conviction_score", 0))
                    risk_usdt = self.pos.equity * (self.cfg.risk_per_trade_pct / 100.0) * size_mult
                    atr_val = float(sig.get("atr") or 0.0)
                    if self.cfg.use_atr_stops and atr_val > 0:
                        self.pos.open_position(
                            direction        = dir_,
                            price            = candle.open,
                            ts               = candle.ts,
                            risk_usdt        = risk_usdt,
                            tp_dist          = atr_val * self.cfg.tp_atr_mult,
                            sl_dist          = atr_val * self.cfg.sl_atr_mult,
                            regime           = sig.get("regime", "expansion"),
                            conviction_score = conv_score,
                            size_mult        = size_mult,
                        )
                    else:
                        self.pos.open_position(
                            direction        = dir_,
                            price            = candle.open,
                            ts               = candle.ts,
                            risk_usdt        = risk_usdt,
                            tp_pct           = self.cfg.tp_pct,
                            sl_pct           = self.cfg.sl_pct,
                            regime           = sig.get("regime", "expansion"),
                            conviction_score = conv_score,
                            size_mult        = size_mult,
                        )

            # 2. Check gap-aware intra-bar TP/SL
            closed = self.pos.on_bar(candle)
            if closed and (closed.pnl or 0.0) <= 0:
                last_loss_bar = idx

            # 3. Check causal crossover signal + confluence & protection gates
            sig_now = signals_by_bar.get(idx)
            if sig_now is not None:
                in_cooldown = self.cfg.cooldown_bars > 0 and (idx - last_loss_bar) < self.cfg.cooldown_bars
                daily_dd_pct = (day_start_equity - self.pos.equity) / max(day_start_equity, 1.0) * 100.0
                daily_locked = self.cfg.max_daily_loss_pct > 0 and daily_dd_pct >= self.cfg.max_daily_loss_pct

                if in_cooldown or daily_locked:
                    protections_blocked += 1
                else:
                    allowed, size_mult, conv_score = evaluate_confluence(
                        direction             = sig_now["action"],
                        htf_trend             = int(htf_trend_arr[idx]),
                        taker_buy_ratio       = float(tbr_arr[idx]),
                        funding_rate          = float(fund_arr[idx]),
                        use_htf_filter        = self.cfg.use_htf_filter,
                        use_conviction_sizing = self.cfg.use_conviction_sizing,
                        use_funding_guard     = self.cfg.use_funding_guard,
                    )
                    if allowed:
                        queued = dict(sig_now)
                        queued["size_mult"] = size_mult
                        queued["conviction_score"] = conv_score
                        self._pending_signal = queued
                        signal_markers.append({
                            "ts":               candle.ts,
                            "action":           sig_now["action"],
                            "price":            candle.close,
                            "regime":           sig_now.get("regime", "expansion"),
                            "conviction_score": conv_score,
                        })
                    else:
                        protections_blocked += 1

            # 4. Mark-to-market equity snapshot
            unrealised = self.pos.unrealized_pnl(candle.close)
            equity_curve.append({
                "ts":     candle.ts,
                "equity": round(self.pos.equity + unrealised, 2),
            })

            if on_bar:
                on_bar(candle, closed or closed_on_fill)

        # Force-close any remaining open trade at final bar close & sync final equity point
        if self.pos.open_trade:
            last_candle = candles[-1]
            self.pos.force_close(last_candle.close, last_candle.ts, "END")
            if equity_curve:
                equity_curve[-1]["equity"] = round(self.pos.equity, 2)

        all_trades = [t.to_dict() for t in self.pos.closed_trades]
        bh_ret = None
        if len(candle_dicts) >= 2 and candle_dicts[0]["c"] > 0:
            bh_ret = (candle_dicts[-1]["c"] / candle_dicts[0]["c"] - 1.0) * 100.0

        metrics = compute_metrics(
            self.pos.closed_trades,
            self.cfg.initial_capital,
            equity_curve,
            timeframe=self.cfg.timeframe,
            benchmark_return_pct=bh_ret,
            protections_blocked=protections_blocked,
        )

        result = BacktestResult(
            config       = self.cfg,
            trades       = all_trades,
            equity_curve = equity_curve,
            metrics      = metrics,
            candles      = candle_dicts,
            signals      = signal_markers,
        )
        logger.info(
            f"[backtest] {len(all_trades)} trades  "
            f"{metrics.get('win_rate_pct', 0):.1f}% WR  "
            f"PnL={metrics.get('total_pnl', 0):.2f}  "
            f"Sharpe={metrics.get('sharpe', 0):.2f}  "
            f"blocked={protections_blocked}"
        )
        return result


def _optimize_on_train(
    base_cfg:         BacktestConfig,
    train_candles:    list[Candle],
    confluence_slice: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[BacktestConfig, dict]:
    """
    Focused grid search on the in-sample training slice.
    Precomputes causal signals per (smooth_period, trend_period) so grid evaluation stays fast.
    """
    n = len(train_candles)
    close_arr = np.fromiter((c.close for c in train_candles), dtype=float, count=n)
    open_arr  = np.fromiter((c.open  for c in train_candles), dtype=float, count=n)
    high_arr  = np.fromiter((c.high  for c in train_candles), dtype=float, count=n)
    low_arr   = np.fromiter((c.low   for c in train_candles), dtype=float, count=n)
    ts_list   = [c.ts for c in train_candles]
    train_feed = CandleFeed(train_candles)

    smooth_grid = sorted({base_cfg.smooth_period, 6, 10, 16})
    trend_grid  = sorted({base_cfg.trend_period, 20, 50, 100})
    if base_cfg.use_atr_stops:
        stop_grid = list(dict.fromkeys([
            (base_cfg.tp_atr_mult, base_cfg.sl_atr_mult),
            (3.5, 1.5),
            (4.5, 1.8),
            (5.0, 2.0),
            (6.0, 2.5),
        ]))
    else:
        stop_grid = list(dict.fromkeys([
            (base_cfg.tp_pct, base_cfg.sl_pct),
            (0.60, 0.25),
            (1.00, 0.40),
            (1.50, 0.60),
            (2.00, 0.80),
        ]))

    best_cfg = base_cfg
    best_score = -float("inf")
    best_train_metrics: dict = {}

    for smooth_p in smooth_grid:
        for trend_p in trend_grid:
            pre = compute_signals(
                close             = close_arr,
                open_             = open_arr,
                timestamps        = ts_list,
                high              = high_arr,
                low               = low_arr,
                smooth_period     = smooth_p,
                use_ema           = base_cfg.use_ema,
                peak_lookback     = base_cfg.peak_lookback,
                avg_period        = base_cfg.avg_period,
                trend_period      = trend_p,
                tp_pct            = base_cfg.tp_pct,
                sl_pct            = base_cfg.sl_pct,
                use_atr_stops     = base_cfg.use_atr_stops,
                atr_period        = base_cfg.atr_period,
                tp_atr_mult       = base_cfg.tp_atr_mult,
                sl_atr_mult       = base_cfg.sl_atr_mult,
                use_trend_confirm = base_cfg.use_trend_confirm,
                max_climax_atr    = base_cfg.max_climax_atr,
            )
            if len(pre["signals_by_bar"]) < 3:
                continue
            for tp_v, sl_v in stop_grid:
                if base_cfg.use_atr_stops:
                    cand_cfg = replace(
                        base_cfg,
                        smooth_period = smooth_p,
                        trend_period  = trend_p,
                        tp_atr_mult   = tp_v,
                        sl_atr_mult   = sl_v,
                    )
                else:
                    cand_cfg = replace(
                        base_cfg,
                        smooth_period = smooth_p,
                        trend_period  = trend_p,
                        tp_pct        = tp_v,
                        sl_pct        = sl_v,
                    )
                res = Backtester(cand_cfg).run(train_feed, precomputed=pre, confluence_cache=confluence_slice)
                m = res.metrics
                if m.get("total_trades", 0) < 5:
                    continue
                score = (
                    float(m.get("sharpe", 0.0))
                    + float(m.get("return_pct", 0.0)) * 0.15
                    - float(m.get("max_drawdown_pct", 0.0)) * 0.25
                )
                if score > best_score:
                    best_score = score
                    best_cfg = cand_cfg
                    best_train_metrics = m

    if not best_train_metrics:
        best_train_metrics = Backtester(base_cfg).run(train_feed, confluence_cache=confluence_slice).metrics

    return best_cfg, best_train_metrics


def run_walk_forward(
    config:         BacktestConfig,
    all_candles:    list[Candle],
    htf_df:         Optional[pd.DataFrame] = None,
    funding_series: Optional[pd.Series] = None,
) -> BacktestResult:
    """
    True rolling Walk-Forward Optimization:
      - Optimizes strategy parameters on each train_bars window
      - Evaluates strictly OOS on non-overlapping chained test_bars
      - Uses causal HTF + taker flow + funding confluence throughout
    """
    n = len(all_candles)
    if config.train_bars < 60 or config.test_bars < 10:
        raise ValueError("train_bars must be >= 60 and test_bars must be >= 10")
    if config.train_bars + config.test_bars > n:
        raise ValueError(
            f"Not enough bars ({n}) for walk-forward: need at least train_bars + test_bars = "
            f"{config.train_bars + config.test_bars}. Increase Bars to load or reduce train/test bars."
        )

    htf_all, tbr_all, fund_all = _build_confluence_arrays(
        all_candles, config.timeframe, htf_df, funding_series
    )

    windows: list[dict] = []
    combined_trades:  list[dict] = []
    combined_equity:  list[dict] = []
    combined_candles: list[dict] = []
    combined_signals: list[dict] = []
    total_blocked = 0

    oos_step = max(config.test_bars, config.step_bars)
    current_equity = config.initial_capital
    next_trade_id = 1
    window_start = 0

    while window_start + config.train_bars + config.test_bars <= n:
        test_start = window_start + config.train_bars
        test_end   = test_start + config.test_bars

        train_slice = all_candles[window_start:test_start]
        train_conf = (
            htf_all[window_start:test_start],
            tbr_all[window_start:test_start],
            fund_all[window_start:test_start],
        )
        best_cfg, train_m = _optimize_on_train(
            replace(config, initial_capital=config.initial_capital),
            train_slice,
            train_conf,
        )

        oos_cfg = replace(best_cfg, initial_capital=current_equity)
        oos_feed = CandleFeed(all_candles[window_start:test_end])
        oos_conf = (
            htf_all[window_start:test_end],
            tbr_all[window_start:test_end],
            fund_all[window_start:test_end],
        )
        bt = Backtester(oos_cfg, start_trade_id=next_trade_id)
        wr = bt.run(oos_feed, start_idx=config.train_bars, confluence_cache=oos_conf)

        current_equity = bt.equity
        next_trade_id += len(wr.trades)
        total_blocked += int(wr.metrics.get("protections_blocked", 0))

        window_metrics = wr.metrics.copy()
        window_metrics["window_start"] = all_candles[test_start].ts
        window_metrics["window_end"]   = all_candles[test_end - 1].ts
        window_metrics["train_return_pct"] = train_m.get("return_pct", 0.0)
        window_metrics["selected_params"] = {
            "use_atr_stops": best_cfg.use_atr_stops,
            "tp_pct":        best_cfg.tp_pct,
            "sl_pct":        best_cfg.sl_pct,
            "tp_atr_mult":   best_cfg.tp_atr_mult,
            "sl_atr_mult":   best_cfg.sl_atr_mult,
            "smooth_period": best_cfg.smooth_period,
            "trend_period":  best_cfg.trend_period,
        }
        windows.append(window_metrics)

        combined_trades.extend(wr.trades)
        combined_equity.extend(wr.equity_curve)
        combined_candles.extend(wr.candles)
        combined_signals.extend(wr.signals)

        window_start += oos_step

    bh_ret = None
    if len(combined_candles) >= 2 and combined_candles[0]["c"] > 0:
        bh_ret = (combined_candles[-1]["c"] / combined_candles[0]["c"] - 1.0) * 100.0

    final_metrics = compute_metrics(
        combined_trades,
        config.initial_capital,
        combined_equity,
        timeframe=config.timeframe,
        benchmark_return_pct=bh_ret,
        protections_blocked=total_blocked,
    )
    final_metrics["walk_forward"] = True
    final_metrics["windows"] = len(windows)

    return BacktestResult(
        config               = config,
        trades               = combined_trades,
        equity_curve         = combined_equity,
        metrics              = final_metrics,
        candles              = combined_candles,
        signals              = combined_signals,
        walk_forward_windows = windows,
    )
