"""
Event types used throughout the backtesting engine.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Direction(str, Enum):
    BUY  = "BUY"
    SELL = "SELL"


class TradeStatus(str, Enum):
    OPEN = "OPEN"
    WIN  = "WIN"
    LOSS = "LOSS"


@dataclass
class Candle:
    ts:     int     # unix seconds (bar open time)
    open:   float
    high:   float
    low:    float
    close:  float
    volume: float


@dataclass
class Signal:
    ts:        int
    signal_ts: int        # bar that triggered the signal
    direction: Direction
    price:     float      # anticipated entry price (next bar open)
    tp:        float
    sl:        float
    regime:    str = "expansion"
    label:     str = ""


@dataclass
class Fill:
    trade_id:  int
    ts:        int
    direction: Direction
    price:     float
    qty:       float
    fee:       float


@dataclass
class TradeRecord:
    id:          int
    direction:   Direction
    entry:       float
    tp:          float
    sl:          float
    qty:         float
    open_ts:     int
    entry_fee:   float
    close_ts:    Optional[int]   = None
    close_price: Optional[float] = None
    exit_fee:    float           = 0.0
    pnl:         Optional[float] = None   # net of fees
    pnl_pct:     Optional[float] = None
    status:      TradeStatus     = TradeStatus.OPEN
    close_reason: str            = ""     # TP | SL | REVERSE | END | MANUAL
    equity_at_close: float       = 0.0
    # ── Audit trail ───────────────────────────────────────────────────────────
    regime:        str   = ""     # market regime tagged at entry
    signal_ts:     int   = 0      # bar that produced the signal (≠ open_ts)
    entry_slippage: float = 0.0   # $ paid to slippage on the way in
    exit_slippage:  float = 0.0   # $ paid to slippage on the way out
    notional:       float = 0.0   # entry × qty, for exposure/leverage checks
    strategy:       str   = ""    # strategy identifier + version

    def to_dict(self) -> dict:
        return {
            "id":           self.id,
            "direction":    self.direction.value,
            "entry":        self.entry,
            "tp":           self.tp,
            "sl":           self.sl,
            "qty":          self.qty,
            "open_ts":      self.open_ts,
            "close_ts":     self.close_ts,
            "close_price":  self.close_price,
            "pnl":          self.pnl,
            "pnl_pct":      self.pnl_pct,
            "status":       self.status.value if self.status else None,
            "close_reason": self.close_reason,
            "equity_at_close": self.equity_at_close,
            "entry_fee":    self.entry_fee,
            "exit_fee":     self.exit_fee,
            "regime":       self.regime,
            "signal_ts":    self.signal_ts,
            "entry_slippage": self.entry_slippage,
            "exit_slippage":  self.exit_slippage,
            "notional":     self.notional,
            "strategy":     self.strategy,
        }
