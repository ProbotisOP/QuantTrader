"""
Position and Trade tracking with intra-bar TP/SL resolution.
"""
from __future__ import annotations
import logging
import time
from typing import Optional

from backtest.engine.events import Candle, Direction, TradeRecord, TradeStatus

logger = logging.getLogger("backtest.position")


class PositionManager:
    """
    Manages a single open position at a time.
    Checks TP/SL against the bar's high/low (intra-bar resolution).
    """

    def __init__(self, fee_pct: float = 0.04, slippage_pct: float = 0.02):
        self.fee_pct       = fee_pct / 100
        self.slippage_pct  = slippage_pct / 100
        self.open_trade:   Optional[TradeRecord] = None
        self.closed_trades: list[TradeRecord]    = []
        self._next_id:     int                   = 1
        self.equity:       float                 = 0.0   # set by backtester

    # ── Open ──────────────────────────────────────────────────────────────────

    def open_position(
        self,
        direction:    Direction,
        price:        float,
        ts:           int,
        risk_usdt:    float,          # USDT to risk if the stop is hit
        tp_pct:       Optional[float] = None,
        sl_pct:       Optional[float] = None,
        tp:           Optional[float] = None,
        sl:           Optional[float] = None,
        max_notional: Optional[float] = None,
        regime:       str = "",
        signal_ts:    int = 0,
        strategy:     str = "",
    ) -> Optional[TradeRecord]:
        """
        Open a position at ``price`` plus slippage.

        TP/SL are anchored to the *realised fill*, not to the price the signal
        was computed from. Passing ``tp_pct``/``sl_pct`` is the correct path:
        it keeps the configured risk:reward intact after slippage moves the
        entry. Absolute ``tp``/``sl`` are honoured for callers that need them,
        but then the true R:R drifts by the slippage amount.

        ``max_notional`` caps ``entry × qty``. Without it, risk-based sizing
        with a tight stop silently implies large leverage: risking 1% of
        $10,000 on a 0.25% stop is a $40,000 position, i.e. 4× the account.
        Returns ``None`` if the position cannot be sized.
        """
        slippage_amt = price * self.slippage_pct
        entry = price + slippage_amt if direction == Direction.BUY else price - slippage_amt

        if tp_pct is not None and sl_pct is not None:
            if direction == Direction.BUY:
                tp = entry * (1 + tp_pct / 100)
                sl = entry * (1 - sl_pct / 100)
            else:
                tp = entry * (1 - tp_pct / 100)
                sl = entry * (1 + sl_pct / 100)
        if tp is None or sl is None:
            logger.warning("[pos] refusing to open: no TP/SL supplied")
            return None

        sl_distance = abs(entry - sl)
        if sl_distance <= 0 or entry <= 0 or risk_usdt <= 0:
            logger.warning(
                f"[pos] refusing to open: entry={entry} sl={sl} risk={risk_usdt}"
            )
            return None

        qty = risk_usdt / sl_distance
        if max_notional is not None and max_notional > 0:
            qty = min(qty, max_notional / entry)
        if qty <= 0:
            logger.warning(f"[pos] refusing to open: computed qty={qty}")
            return None

        entry_fee = entry * qty * self.fee_pct

        trade = TradeRecord(
            id             = self._next_id,
            direction      = direction,
            entry          = round(entry, 4),
            tp             = round(float(tp), 4),
            sl             = round(float(sl), 4),
            qty            = round(qty, 8),
            open_ts        = ts,
            entry_fee      = round(entry_fee, 6),
            regime         = regime,
            signal_ts      = signal_ts,
            entry_slippage = round(slippage_amt * qty, 6),
            notional       = round(entry * qty, 4),
            strategy       = strategy,
        )
        self._next_id += 1
        self.open_trade = trade
        logger.debug(
            f"[pos] OPEN #{trade.id} {direction.value} @ {entry:.2f} qty={qty:.8f} "
            f"notional={trade.notional:.2f} TP={trade.tp} SL={trade.sl}"
        )
        return trade

    # ── Check bar ─────────────────────────────────────────────────────────────

    def on_bar(self, candle: Candle) -> Optional[TradeRecord]:
        """
        Resolve TP/SL against the bar's high/low range.

        Ambiguity policy: when a single bar's range contains BOTH the stop and
        the target, 15m OHLC cannot say which was touched first, so the **stop
        is always taken**. This is deliberately pessimistic. Choosing the
        favourable fill here is the single easiest way to manufacture a
        profitable-looking backtest, and resolving it honestly requires
        higher-resolution (1m or tick) data.
        """
        t = self.open_trade
        if not t:
            return None

        if t.direction == Direction.BUY:
            if candle.low <= t.sl:
                return self._close(t, t.sl, candle.ts, TradeStatus.LOSS, "SL")
            if candle.high >= t.tp:
                return self._close(t, t.tp, candle.ts, TradeStatus.WIN, "TP")
        else:  # SELL
            if candle.high >= t.sl:
                return self._close(t, t.sl, candle.ts, TradeStatus.LOSS, "SL")
            if candle.low <= t.tp:
                return self._close(t, t.tp, candle.ts, TradeStatus.WIN, "TP")
        return None

    # ── Force close ───────────────────────────────────────────────────────────

    def force_close(self, price: float, ts: int, reason: str = "REVERSE") -> Optional[TradeRecord]:
        """Close at market. WIN/LOSS is decided by realised net PnL in ``_close``."""
        t = self.open_trade
        if not t:
            return None
        return self._close(t, price, ts, None, reason)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def unrealized_pnl(self, price: float) -> float:
        """Mark-to-market PnL, net of the fee already paid to enter."""
        t = self.open_trade
        if not t:
            return 0.0
        raw = (price - t.entry) if t.direction == Direction.BUY else (t.entry - price)
        return round(raw * t.qty - t.entry_fee, 4)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _close(
        self,
        t:       TradeRecord,
        price:   float,
        ts:      int,
        status:  Optional[TradeStatus],
        reason:  str,
    ) -> TradeRecord:
        """
        Settle a trade.

        ``status`` is ignored: WIN/LOSS is always decided by realised PnL *after*
        fees and slippage, so ``win_rate`` means "share of trades that actually
        made money". ``close_reason`` (TP/SL/REVERSE/END) records the mechanism.
        A take-profit that nets negative after costs is a LOSS, and saying
        otherwise is how a losing strategy reports a good win rate.
        """
        slippage_amt = price * self.slippage_pct
        close_price = price - slippage_amt if t.direction == Direction.BUY else price + slippage_amt
        exit_fee = close_price * t.qty * self.fee_pct
        gross_pnl = ((close_price - t.entry) if t.direction == Direction.BUY
                     else (t.entry - close_price)) * t.qty
        net_pnl = gross_pnl - t.entry_fee - exit_fee

        t.close_ts     = ts
        t.close_price  = round(close_price, 4)
        t.exit_fee     = round(exit_fee, 6)
        t.exit_slippage = round(slippage_amt * t.qty, 6)
        t.pnl          = round(net_pnl, 6)
        t.pnl_pct      = (round(net_pnl / t.notional * 100, 4)
                          if t.notional > 0 else 0.0)
        t.status       = TradeStatus.WIN if net_pnl > 0 else TradeStatus.LOSS
        t.close_reason = reason
        t.equity_at_close = round(self.equity + net_pnl, 4)
        self.equity += net_pnl

        self.closed_trades.append(t)
        self.open_trade = None
        logger.debug(f"[pos] CLOSE #{t.id} {t.direction.value} @ {close_price:.2f}  "
                     f"PnL={net_pnl:.2f}  [{t.status.value}/{reason}]")
        return t
