"""
Core backtest event loop.

Flow per bar:
  1. Check intra-bar TP/SL on open position
  2. Run strategy → get signals
  3. If new signal → open/reverse position (at *next* bar open)
"""
from __future__ import annotations
import logging
from dataclasses import replace
from typing import Callable, Optional

from backtest.config import BacktestConfig, BacktestResult
from backtest.data.feed import CandleFeed, candles_to_df, df_to_candles
from backtest.engine.events import Candle, Direction, TradeRecord
from backtest.engine.position import PositionManager
from backtest.metrics.calculator import bars_per_year, buy_and_hold, compute_metrics

logger = logging.getLogger("backtest.engine")

# Bumped whenever signal semantics change, so stored trades stay attributable.
STRATEGY_ID = "volatility_derivative/v2.1-closedbar"


class Backtester:
    """
    Runs the volatility-derivative strategy against a CandleFeed with
    no-lookahead sequencing and cost-aware execution.

    Sequencing per bar, in this order:
      1. fill any signal queued by the previous bar, at THIS bar's open
      2. resolve TP/SL against this bar's high/low (stop wins ties)
      3. run the strategy on bars[0..i] and queue a signal for the next open
      4. mark equity to this bar's close

    Step 3 comes after step 1 so a signal can never be filled on the bar that
    produced it.
    """

    def __init__(
        self,
        config: BacktestConfig,
        trade_from_index: int = 0,
        signal_mode: str = "precomputed",
        strategy=None,
    ):
        self.cfg = config
        self.pos = PositionManager(
            fee_pct      = config.fee_pct,
            slippage_pct = config.slippage_pct,
        )
        self.equity       = config.initial_capital
        self.pos.equity   = self.equity
        self._pending_signal: Optional[dict] = None   # signal waiting for next-bar open
        # Bars needed before any indicator is warm. Derived, not guessed.
        self._min_history = max(
            config.trend_period,
            config.smooth_period + config.peak_lookback + config.avg_period,
        ) + 2
        # Bars before this index are replayed for indicator warm-up only.
        self._trade_from_index = max(0, trade_from_index)
        if signal_mode not in ("precomputed", "incremental"):
            raise ValueError("signal_mode must be 'precomputed' or 'incremental'")
        # "precomputed" runs the strategy once over the whole series and indexes
        # the signals by bar; "incremental" re-runs it on bars[0..i] every bar.
        # Both are look-ahead free because every indicator is causal, and
        # tests/test_no_lookahead.py asserts the two produce identical signals.
        # precomputed is O(n) where incremental is O(n^2), which is the
        # difference between a 5-second run and an unusable one at 20k bars.
        self.signal_mode = signal_mode

        # A Strategy object takes precedence; otherwise fall back to the legacy
        # volatility_derivative path so existing callers are unaffected.
        self.strategy = strategy
        if self.strategy is None and config.strategy_name:
            from backtest.strategy import build_strategy
            self.strategy = build_strategy(config.strategy_name,
                                           **(config.strategy_params or {}))
        if self.strategy is not None:
            self._min_history = 2
            self.signal_mode = "precomputed"
        self.strategy_id = (
            f"{self.strategy.name}/v{self.strategy.version}"
            if self.strategy is not None else STRATEGY_ID
        )

    def _signal_for_bar(self, analyse, history: list, candle) -> Optional[dict]:
        """
        Incremental path: run the strategy on ``bars[0..i]`` only.

        Kept as the reference implementation. It is what proves the fast path is
        honest — it structurally cannot see beyond ``candle`` because nothing
        past it is in ``history``.
        """
        result = analyse(
            candles_to_df(history),
            smooth_period   = self.cfg.smooth_period,
            use_ema         = self.cfg.use_ema,
            peak_lookback   = self.cfg.peak_lookback,
            avg_period      = self.cfg.avg_period,
            trend_period    = self.cfg.trend_period,
            tp_pct          = self.cfg.tp_pct,
            sl_pct          = self.cfg.sl_pct,
            last_bar_closed = True,   # the feed only contains finished bars
            max_signals     = 1,
            include_series  = False,
        )
        signals = result.get("signals_history", [])
        if not signals:
            return None
        last_sig = signals[-1]
        # Only a signal produced by the bar that just closed may be queued.
        return last_sig if last_sig.get("signal_ts") == candle.ts else None

    def run(self, feed: CandleFeed, on_bar: Optional[Callable] = None) -> BacktestResult:
        """
        Run backtest on a CandleFeed.
        on_bar(candle, trade_or_none) called each bar (used by replayer for streaming).
        """
        from agents.volatility_derivative import analyse

        equity_curve: list[dict]  = []
        signal_markers: list[dict] = []
        candle_dicts: list[dict]   = []

        # The per-bar history slice is only needed by the incremental path.
        needs_history = self.strategy is None and self.signal_mode == "incremental"
        all_candles = list(feed.stream(with_history=needs_history))
        all_candles_only = [c for c, _ in all_candles]
        total       = len(all_candles)
        opened_at_step: Optional[int] = None

        # Precomputed mode: one pass over the whole series, signals indexed by
        # the bar that produced them. Identical output to the per-bar path
        # because every indicator only looks backwards.
        precomputed: dict[int, dict] = {}
        if self.strategy is not None and all_candles_only:
            for s in self.strategy.generate(
                candles_to_df(all_candles_only), last_bar_closed=True
            ):
                precomputed[int(s.signal_ts)] = {
                    "action": s.action,
                    "signal_ts": int(s.signal_ts),
                    "regime": s.regime,
                    "sl_pct": s.sl_pct,
                    "tp_pct": s.tp_pct,
                    "label": s.label,
                }
        elif self.signal_mode == "precomputed" and all_candles_only:
            full = analyse(
                candles_to_df(all_candles_only),
                smooth_period   = self.cfg.smooth_period,
                use_ema         = self.cfg.use_ema,
                peak_lookback   = self.cfg.peak_lookback,
                avg_period      = self.cfg.avg_period,
                trend_period    = self.cfg.trend_period,
                tp_pct          = self.cfg.tp_pct,
                sl_pct          = self.cfg.sl_pct,
                last_bar_closed = True,
                max_signals     = None,
                include_series  = False,
            )
            for s in full.get("signals_history", []):
                precomputed[int(s["signal_ts"])] = s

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
                action = sig["action"]
                if self.cfg.invert_signals:
                    action = "SELL" if action == "BUY" else "BUY"
                dir_ = Direction(action)

                # Reverse if opposite direction already open
                if self.pos.open_trade and self.pos.open_trade.direction != dir_:
                    closed_on_fill = self.pos.force_close(candle.open, candle.ts, "REVERSE")
                    if closed_on_fill:
                        self.equity += closed_on_fill.pnl or 0.0
                        self.pos.equity = self.equity
                        opened_at_step = None

                if not self.pos.open_trade:
                    risk_usdt = self.equity * (self.cfg.risk_per_trade_pct / 100)
                    # TP/SL are derived from the realised fill inside
                    # open_position, not from the signal bar's close, so the
                    # configured risk:reward survives slippage. A strategy may
                    # override the geometry per signal.
                    opened = self.pos.open_position(
                        direction    = dir_,
                        price        = candle.open,
                        ts           = candle.ts,
                        risk_usdt    = risk_usdt,
                        tp_pct       = sig.get("tp_pct") or self.cfg.tp_pct,
                        sl_pct       = sig.get("sl_pct") or self.cfg.sl_pct,
                        max_notional = self.equity * self.cfg.max_leverage,
                        regime       = sig.get("regime", ""),
                        signal_ts    = int(sig.get("signal_ts") or 0),
                        strategy     = self.strategy_id,
                    )
                    if opened:
                        opened_at_step = step

            # ── 2. Check intra-bar TP/SL ──────────────────────────────────────
            closed = self.pos.on_bar(candle)
            if closed:
                self.equity += closed.pnl or 0.0
                self.pos.equity = self.equity
                opened_at_step = None

            # ── 2b. Time-based exit ───────────────────────────────────────────
            # Checked after TP/SL so a bar that would have hit either resolves on
            # its own terms first; the clock is a backstop, not a competing exit.
            if (self.cfg.max_holding_bars and self.pos.open_trade
                    and opened_at_step is not None
                    and step - opened_at_step >= self.cfg.max_holding_bars):
                timed = self.pos.force_close(candle.close, candle.ts, "TIME")
                if timed:
                    self.equity += timed.pnl or 0.0
                    self.pos.equity = self.equity
                    closed = closed or timed
                    opened_at_step = None

            # ── 3. Signal for this bar ────────────────────────────────────────
            warm = (step + 1) >= self._min_history
            if warm and step >= self._trade_from_index:
                if needs_history:
                    last_sig = self._signal_for_bar(analyse, history, candle)
                else:
                    last_sig = precomputed.get(candle.ts)

                if last_sig is not None:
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

        # Force-close any remaining open trade at the last bar's close, and keep
        # the equity curve consistent with it (the old code updated equity but
        # left the final curve point showing the pre-close value).
        if self.pos.open_trade and all_candles:
            last_candle = all_candles[-1][0]
            forced = self.pos.force_close(last_candle.close, last_candle.ts, "END")
            if forced:
                self.equity += forced.pnl or 0.0
                self.pos.equity = self.equity
                if equity_curve:
                    equity_curve[-1]["equity"] = round(self.equity, 2)

        all_trades = [t.to_dict() for t in self.pos.closed_trades]
        benchmark  = buy_and_hold(all_candles_only, self.cfg.initial_capital)
        metrics    = compute_metrics(
            self.pos.closed_trades,
            self.cfg.initial_capital,
            equity_curve,
            bars_per_year = bars_per_year(self.cfg.timeframe),
            benchmark     = benchmark,
            min_trades    = self.cfg.min_trades_for_significance,
        )

        result = BacktestResult(
            config       = self.cfg,
            trades       = all_trades,
            equity_curve = equity_curve,
            metrics      = metrics,
            candles      = candle_dicts,
            signals      = signal_markers,
        )
        def _n(key: str, default: float = 0.0) -> float:
            """Metrics may legitimately be None (undefined for this sample)."""
            v = metrics.get(key)
            return default if v is None else float(v)

        logger.info(
            "[backtest] %s  %d trades  %.1f%% WR  PnL=%.2f  Sharpe=%.2f",
            self.strategy_id, len(all_trades), _n("win_rate_pct"),
            _n("total_pnl"), _n("sharpe"),
        )
        return result


def run_walk_forward(config: BacktestConfig, all_candles: list) -> BacktestResult:
    """
    Sequential out-of-sample window test with **fixed** parameters.

    What this does NOT do — and the old version did not do either, while calling
    itself walk-forward: it does not fit anything on ``train_bars``. The training
    span is skipped so the first test window starts on genuinely unseen data, but
    the parameters are whatever ``config`` already holds. For real walk-forward
    with per-window parameter selection see
    ``backtest.research.walkforward.run_walk_forward_optimised``.

    Two correctness fixes over the previous implementation:

    * ``step_bars`` is forced to at least ``test_bars``. It defaulted to 150
      against a 300-bar window, so consecutive windows overlapped by half and
      every trade in the overlap was counted twice — inflating ``total_trades``
      and ``total_pnl`` by roughly 2x.
    * Each window is preceded by ``warmup_bars`` of history that the strategy
      may read but not trade, so indicators are warm. Previously each window
      began cold, silently suppressing signals in its first ~60 bars.

    Equity compounds across windows so the aggregate curve — and therefore the
    aggregate drawdown — is continuous instead of a sawtooth reset.
    """
    n = len(all_candles)
    step = max(config.step_bars, config.test_bars)
    if config.step_bars < config.test_bars:
        logger.warning(
            "[walkforward] step_bars=%d < test_bars=%d would overlap windows and "
            "double-count trades; using step=%d",
            config.step_bars, config.test_bars, step,
        )

    windows: list[dict] = []
    combined_trades: list[dict] = []
    combined_equity: list[dict] = []
    combined_candles: list[dict] = []
    combined_signals: list[dict] = []

    equity = config.initial_capital
    window_start = 0
    seen_ts: set[int] = set()

    while window_start + config.train_bars + config.test_bars <= n:
        test_start = window_start + config.train_bars
        test_end = test_start + config.test_bars

        warm_start = max(0, test_start - config.warmup_bars)
        warm_len = test_start - warm_start

        window_cfg = replace(config, initial_capital=equity)
        feed = CandleFeed(all_candles[warm_start:test_end])
        bt = Backtester(window_cfg, trade_from_index=warm_len)
        wr = bt.run(feed)

        # Only the tradable span belongs in the aggregate.
        tradable = wr.candles[warm_len:]
        tradable_curve = wr.equity_curve[warm_len:]

        wm = dict(wr.metrics)
        wm["window_start"] = all_candles[test_start].ts
        wm["window_end"] = all_candles[test_end - 1].ts
        wm["window_index"] = len(windows)
        wm["starting_equity"] = round(equity, 2)
        windows.append(wm)

        for t in wr.trades:
            if t["open_ts"] not in seen_ts:
                seen_ts.add(t["open_ts"])
                combined_trades.append(t)
        combined_equity.extend(tradable_curve)
        combined_candles.extend(tradable)
        combined_signals.extend(wr.signals)

        if tradable_curve:
            equity = float(tradable_curve[-1]["equity"])
        window_start += step

    if not windows:
        logger.warning(
            "[walkforward] %d bars is not enough for train_bars=%d + test_bars=%d",
            n, config.train_bars, config.test_bars,
        )

    benchmark = buy_and_hold(
        [c for c, _ in CandleFeed(all_candles[config.train_bars:]).stream()],
        config.initial_capital,
    ) if n > config.train_bars else {}

    final_metrics = compute_metrics(
        combined_trades,
        config.initial_capital,
        combined_equity,
        bars_per_year=bars_per_year(config.timeframe),
        benchmark=benchmark,
        min_trades=config.min_trades_for_significance,
    )
    final_metrics.update({
        "walk_forward": True,
        "windows": len(windows),
        "parameters_refit_per_window": False,
        "step_bars_used": step,
        "windows_overlap": False,
    })

    return BacktestResult(
        config               = config,
        trades               = combined_trades,
        equity_curve         = combined_equity,
        metrics              = final_metrics,
        candles              = combined_candles,
        signals              = combined_signals,
        walk_forward_windows = windows,
    )
