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
    - Anchors TP/SL from actual slipped entry fill price
    - Fee- and slippage-aware risk sizing capped by max_leverage
    - Gap-aware conservative intra-bar TP/SL resolution (SL before TP)
    """

    def __init__(
        self,
        fee_pct:      float = 0.0,
        slippage_pct: float = 0.0,
        max_leverage: float = 1.0,
        initial_equity: float = 0.0,
        start_trade_id: int = 1,
    ):
        self.fee_pct        = max(0.0, fee_pct) / 100.0
        self.slippage_pct   = max(0.0, slippage_pct) / 100.0
        self.max_leverage   = max(0.01, max_leverage)
        self.open_trade:    Optional[TradeRecord] = None
        self.closed_trades: list[TradeRecord]     = []
        self._next_id:      int                   = start_trade_id
        self.equity:        float                 = initial_equity

    def open_position(
        self,
        direction: Direction,
        price:     float,
        ts:        int,
        risk_usdt: float,
        tp_dist:   Optional[float] = None,
        sl_dist:   Optional[float] = None,
        tp_pct:    Optional[float] = None,
        sl_pct:    Optional[float] = None,
        tp:               Optional[float] = None,
        sl:               Optional[float] = None,
        regime:           str = "expansion",
        conviction_score: int = 0,
        size_mult:        float = 1.0,
    ) -> Optional[TradeRecord]:
        if self.equity <= 0 or risk_usdt <= 0 or price <= 0:
            return None

        entry = price * (1.0 + self.slippage_pct) if direction == Direction.BUY else price * (1.0 - self.slippage_pct)
        if entry <= 0:
            return None

        if tp_dist is not None and sl_dist is not None and tp_dist > 0 and sl_dist > 0:
            if direction == Direction.BUY:
                tp_val = entry + tp_dist
                sl_val = max(0.0001, entry - sl_dist)
            else:
                tp_val = max(0.0001, entry - tp_dist)
                sl_val = entry + sl_dist
        elif tp_pct is not None and sl_pct is not None:
            if direction == Direction.BUY:
                tp_val = entry * (1.0 + tp_pct / 100.0)
                sl_val = entry * (1.0 - sl_pct / 100.0)
            else:
                tp_val = entry * (1.0 - tp_pct / 100.0)
                sl_val = entry * (1.0 + sl_pct / 100.0)
        elif tp is not None and sl is not None:
            tp_val, sl_val = tp, sl
        else:
            return None

        # Worst-case per-unit loss at stop-loss including exit slippage and round-trip fees
        sl_exit = sl_val * (1.0 - self.slippage_pct) if direction == Direction.BUY else sl_val * (1.0 + self.slippage_pct)
        price_risk_per_unit = (entry - sl_exit) if direction == Direction.BUY else (sl_exit - entry)
        fee_per_unit = (entry + max(0.0, sl_exit)) * self.fee_pct
        total_risk_per_unit = price_risk_per_unit + fee_per_unit
        if total_risk_per_unit <= 0:
            return None

        qty_by_risk = risk_usdt / total_risk_per_unit
        max_notional = self.equity * self.max_leverage
        max_qty = max_notional / entry
        qty = min(qty_by_risk, max_qty)
        if qty <= 0:
            return None

        entry_fee = entry * qty * self.fee_pct

        trade = TradeRecord(
            id               = self._next_id,
            direction        = direction,
            entry            = round(entry, 4),
            tp               = round(tp_val, 4),
            sl               = round(sl_val, 4),
            qty              = round(qty, 6),
            open_ts          = ts,
            entry_fee        = round(entry_fee, 4),
            regime           = regime or "expansion",
            conviction_score = conviction_score,
            size_mult        = round(size_mult, 2),
        )
        self._next_id += 1
        self.open_trade = trade
        logger.debug(f"[pos] OPEN #{trade.id} {direction.value} @ {entry:.2f}  qty={qty:.6f}  TP={trade.tp}  SL={trade.sl}")
        return trade

    def on_bar(self, candle: Candle) -> Optional[TradeRecord]:
        """
        Gap-aware conservative intra-bar TP/SL check (SL checked before TP).
        Limit TP fills at exact TP (or favorable gap open); stop SL incurs adverse slippage.
        """
        t = self.open_trade
        if not t:
            return None

        if t.direction == Direction.BUY:
            if candle.open <= t.sl:
                return self._close(t, candle.open, candle.ts, "SL", apply_slippage=True)
            if candle.open >= t.tp:
                return self._close(t, candle.open, candle.ts, "TP", apply_slippage=False)
            if candle.low <= t.sl:
                return self._close(t, t.sl, candle.ts, "SL", apply_slippage=True)
            if candle.high >= t.tp:
                return self._close(t, t.tp, candle.ts, "TP", apply_slippage=False)
        else:
            if candle.open >= t.sl:
                return self._close(t, candle.open, candle.ts, "SL", apply_slippage=True)
            if candle.open <= t.tp:
                return self._close(t, candle.open, candle.ts, "TP", apply_slippage=False)
            if candle.high >= t.sl:
                return self._close(t, t.sl, candle.ts, "SL", apply_slippage=True)
            if candle.low <= t.tp:
                return self._close(t, t.tp, candle.ts, "TP", apply_slippage=False)
        return None

    def force_close(self, price: float, ts: int, reason: str = "REVERSE") -> Optional[TradeRecord]:
        t = self.open_trade
        if not t:
            return None
        return self._close(t, price, ts, reason, apply_slippage=True)

    def unrealized_pnl(self, price: float) -> float:
        t = self.open_trade
        if not t:
            return 0.0
        raw = (price - t.entry) if t.direction == Direction.BUY else (t.entry - price)
        return round(raw * t.qty - t.entry_fee, 4)

    def _close(
        self,
        t:              TradeRecord,
        price:          float,
        ts:             int,
        reason:         str,
        apply_slippage: bool = True,
    ) -> TradeRecord:
        slippage = (price * self.slippage_pct) if apply_slippage else 0.0
        close_price = price - slippage if t.direction == Direction.BUY else price + slippage
        close_price = max(0.0, close_price)
        exit_fee = close_price * t.qty * self.fee_pct
        gross_pnl = ((close_price - t.entry) if t.direction == Direction.BUY
                     else (t.entry - close_price)) * t.qty
        net_pnl = gross_pnl - t.entry_fee - exit_fee
        status = TradeStatus.WIN if net_pnl > 0 else TradeStatus.LOSS

        t.close_ts        = ts
        t.close_price     = round(close_price, 4)
        t.exit_fee        = round(exit_fee, 4)
        t.pnl             = round(net_pnl, 4)
        notional          = t.entry * t.qty
        t.pnl_pct         = round(net_pnl / notional * 100.0, 4) if notional > 0 else 0.0
        t.status          = status
        t.close_reason    = reason
        self.equity       = round(self.equity + net_pnl, 4)
        t.equity_at_close = self.equity

        self.closed_trades.append(t)
        self.open_trade = None
        logger.debug(f"[pos] CLOSE #{t.id} {t.direction.value} @ {close_price:.2f}  PnL={net_pnl:.2f}  [{status.value}]")
        return t
