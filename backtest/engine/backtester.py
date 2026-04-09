"""
Core backtest event loop.

Flow per bar:
  1. Check intra-bar TP/SL on open position
  2. Run strategy → get signals
  3. If new signal → open/reverse position (at *next* bar open)
"""
from __future__ import annotations
import logging
from typing import Callable, Optional

from backtest.config import BacktestConfig, BacktestResult
from backtest.data.feed import CandleFeed, candles_to_df, df_to_candles
from backtest.engine.events import Candle, Direction, TradeRecord
from backtest.engine.position import PositionManager
from backtest.metrics.calculator import compute_metrics

logger = logging.getLogger("backtest.engine")


class Backtester:
    """
    Runs the volatility-derivative strategy against a CandleFeed
    with correct no-lookahead, realistic fee+slippage execution.
    """

    def __init__(self, config: BacktestConfig):
        self.cfg = config
        self.pos = PositionManager(
            fee_pct      = config.fee_pct,
            slippage_pct = config.slippage_pct,
        )
        self.equity       = config.initial_capital
        self.pos.equity   = self.equity
        self._pending_signal: Optional[dict] = None   # signal waiting for next-bar open

    def run(self, feed: CandleFeed, on_bar: Optional[Callable] = None) -> BacktestResult:
        """
        Run backtest on a CandleFeed.
        on_bar(candle, trade_or_none) called each bar (used by replayer for streaming).
        """
        from agents.volatility_derivative import analyse

        equity_curve: list[dict]  = []
        signal_markers: list[dict] = []
        candle_dicts: list[dict]   = []

        all_candles = list(feed.stream())
        total       = len(all_candles)

        for step, (candle, history) in enumerate(all_candles):
            candle_dicts.append({
                "t": candle.ts, "o": candle.open, "h": candle.high,
                "l": candle.low, "c": candle.close, "v": candle.volume,
            })

            # ── 1. Fill pending signal at this bar's open ─────────────────────
            closed_on_fill = None
            if self._pending_signal:
                sig = self._pending_signal
                self._pending_signal = None
                dir_ = Direction(sig["action"])

                # Reverse if opposite direction already open
                if self.pos.open_trade and self.pos.open_trade.direction != dir_:
                    closed_on_fill = self.pos.force_close(candle.open, candle.ts, "REVERSE")
                    if closed_on_fill:
                        self.equity += closed_on_fill.pnl or 0.0
                        self.pos.equity = self.equity

                if not self.pos.open_trade:
                    risk_usdt = self.equity * (self.cfg.risk_per_trade_pct / 100)
                    self.pos.open_position(
                        direction  = dir_,
                        price      = candle.open,
                        tp         = sig["tp"],
                        sl         = sig["sl"],
                        ts         = candle.ts,
                        risk_usdt  = risk_usdt,
                    )
                    if self.pos.open_trade:
                        self.pos.open_trade.tp = sig["tp"]
                        self.pos.open_trade.sl = sig["sl"]

            # ── 2. Check intra-bar TP/SL ──────────────────────────────────────
            closed = self.pos.on_bar(candle)
            if closed:
                self.equity += closed.pnl or 0.0
                self.pos.equity = self.equity

            # ── 3. Run strategy on history up to this bar ─────────────────────
            if len(history) >= 60:   # need enough bars for indicators
                df = candles_to_df(history)
                result = analyse(
                    df,
                    smooth_period = self.cfg.smooth_period,
                    use_ema       = self.cfg.use_ema,
                    peak_lookback = self.cfg.peak_lookback,
                    avg_period    = self.cfg.avg_period,
                    trend_period  = self.cfg.trend_period,
                    tp_pct        = self.cfg.tp_pct,
                    sl_pct        = self.cfg.sl_pct,
                )

                signals = result.get("signals_history", [])
                if signals:
                    last_sig = signals[-1]
                    # Only queue if this signal is for the current bar (ts == candle.ts or signal_ts == candle.ts)
                    if last_sig.get("signal_ts") == candle.ts:
                        self._pending_signal = last_sig
                        signal_markers.append({
                            "ts":     candle.ts,
                            "action": last_sig["action"],
                            "price":  candle.close,
                            "regime": last_sig.get("regime", ""),
                        })

            # ── 4. Equity snapshot ────────────────────────────────────────────
            unrealised = self.pos.unrealized_pnl(candle.close)
            equity_curve.append({
                "ts":     candle.ts,
                "equity": round(self.equity + unrealised, 2),
            })

            if on_bar:
                on_bar(candle, closed or closed_on_fill)

        # Force-close any remaining open trade at last bar close
        if self.pos.open_trade:
            last_candle = all_candles[-1][0] if all_candles else None
            if last_candle:
                forced = self.pos.force_close(last_candle.close, last_candle.ts, "END")
                if forced:
                    self.equity += forced.pnl or 0.0

        all_trades = [t.to_dict() for t in self.pos.closed_trades]
        metrics    = compute_metrics(self.pos.closed_trades, self.cfg.initial_capital, equity_curve)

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
            f"Sharpe={metrics.get('sharpe', 0):.2f}"
        )
        return result


def run_walk_forward(config: BacktestConfig, all_candles: list) -> BacktestResult:
    """
    Sliding-window walk-forward test.
    Each window: train on train_bars, test on test_bars (strict OOS).
    Returns aggregated result with per-window breakdown.
    """
    windows  = []
    combined_trades:  list[dict] = []
    combined_equity:  list[dict] = []
    combined_candles: list[dict] = []
    combined_signals: list[dict] = []
    n = len(all_candles)
    window_start = 0

    while window_start + config.train_bars + config.test_bars <= n:
        test_start = window_start + config.train_bars
        test_end   = test_start + config.test_bars

        test_feed = CandleFeed(all_candles[test_start:test_end])
        bt = Backtester(config)
        wr = bt.run(test_feed)

        window_metrics = wr.metrics.copy()
        window_metrics["window_start"] = all_candles[test_start].ts if all_candles else 0
        window_metrics["window_end"]   = all_candles[test_end - 1].ts if all_candles else 0
        windows.append(window_metrics)

        combined_trades.extend(wr.trades)
        combined_equity.extend(wr.equity_curve)
        combined_candles.extend(wr.candles)
        combined_signals.extend(wr.signals)

        window_start += config.step_bars

    # Final combined metrics
    from backtest.engine.events import TradeRecord, TradeStatus
    final_metrics = {
        "total_trades":    len(combined_trades),
        "win_rate_pct":    (sum(1 for t in combined_trades if t.get("status") == "WIN") /
                            max(len(combined_trades), 1) * 100),
        "total_pnl":       sum(t.get("pnl") or 0 for t in combined_trades),
        "walk_forward":    True,
        "windows":         len(windows),
    }

    result = BacktestResult(
        config               = config,
        trades               = combined_trades,
        equity_curve         = combined_equity,
        metrics              = final_metrics,
        candles              = combined_candles,
        signals              = combined_signals,
        walk_forward_windows = windows,
    )
    return result
