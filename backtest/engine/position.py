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
        direction: Direction,
        price:     float,
        tp:        float,
        sl:        float,
        ts:        int,
        risk_usdt: float,     # USDT to risk on this trade
    ) -> TradeRecord:
        # Apply slippage to entry
        slippage = price * self.slippage_pct
        entry = price + slippage if direction == Direction.BUY else price - slippage

        # Position sizing: risk_usdt / (entry - sl) in price terms
        sl_distance = abs(entry - sl)
        qty = risk_usdt / sl_distance if sl_distance > 0 else 0.0

        entry_fee = entry * qty * self.fee_pct

        trade = TradeRecord(
            id          = self._next_id,
            direction   = direction,
            entry       = round(entry, 4),
            tp          = tp,
            sl          = sl,
            qty         = round(qty, 6),
            open_ts     = ts,
            entry_fee   = round(entry_fee, 4),
        )
        self._next_id += 1
        self.open_trade = trade
        logger.debug(f"[pos] OPEN #{trade.id} {direction.value} @ {entry:.2f}  qty={qty:.6f}  TP={tp}  SL={sl}")
        return trade

    # ── Check bar ─────────────────────────────────────────────────────────────

    def on_bar(self, candle: Candle) -> Optional[TradeRecord]:
        """
        Check intra-bar TP/SL. Returns the closed TradeRecord if triggered, else None.
        Uses bar open → low/high order heuristic:
          SL checked before TP (conservative — can't tell which hit first).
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
        t = self.open_trade
        if not t:
            return None
        pnl_raw = (price - t.entry) if t.direction == Direction.BUY else (t.entry - price)
        outcome = TradeStatus.WIN if pnl_raw > 0 else TradeStatus.LOSS
        return self._close(t, price, ts, outcome, reason)

    # ── Stats ─────────────────────────────────────────────────────────────────

    def unrealized_pnl(self, price: float) -> float:
        t = self.open_trade
        if not t:
            return 0.0
        raw = (price - t.entry) if t.direction == Direction.BUY else (t.entry - price)
        return round(raw * t.qty, 4)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _close(
        self,
        t:       TradeRecord,
        price:   float,
        ts:      int,
        status:  TradeStatus,
        reason:  str,
    ) -> TradeRecord:
        slippage = price * self.slippage_pct
        close_price = price - slippage if t.direction == Direction.BUY else price + slippage
        exit_fee = close_price * t.qty * self.fee_pct
        gross_pnl = ((close_price - t.entry) if t.direction == Direction.BUY
                     else (t.entry - close_price)) * t.qty
        net_pnl = gross_pnl - t.entry_fee - exit_fee

        t.close_ts    = ts
        t.close_price = round(close_price, 4)
        t.exit_fee    = round(exit_fee, 4)
        t.pnl         = round(net_pnl, 4)
        t.pnl_pct     = round(net_pnl / (t.entry * t.qty) * 100, 4) if t.entry * t.qty > 0 else 0.0
        t.status       = status
        t.close_reason = reason
        t.equity_at_close = round(self.equity + net_pnl, 4)
        self.equity += net_pnl

        self.closed_trades.append(t)
        self.open_trade = None
        logger.debug(f"[pos] CLOSE #{t.id} {t.direction.value} @ {close_price:.2f}  PnL={net_pnl:.2f}  [{status.value}]")
        return t
