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
    ts:             int     # unix seconds (bar open time)
    open:           float
    high:           float
    low:            float
    close:          float
    volume:         float
    taker_buy_base: float = 0.0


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
    status:          TradeStatus     = TradeStatus.OPEN
    close_reason:    str             = ""     # TP | SL | REVERSE | END | MANUAL
    equity_at_close:  float           = 0.0
    regime:           str             = "expansion"
    conviction_score: int             = 0
    size_mult:        float           = 1.0

    def to_dict(self) -> dict:
        return {
            "id":               self.id,
            "direction":        self.direction.value,
            "entry":            self.entry,
            "tp":               self.tp,
            "sl":               self.sl,
            "qty":              self.qty,
            "notional":         round(self.entry * self.qty, 2),
            "open_ts":          self.open_ts,
            "close_ts":         self.close_ts,
            "close_price":      self.close_price,
            "pnl":              self.pnl,
            "pnl_pct":          self.pnl_pct,
            "status":           self.status.value if self.status else None,
            "close_reason":     self.close_reason,
            "equity_at_close":  self.equity_at_close,
            "entry_fee":        self.entry_fee,
            "exit_fee":         self.exit_fee,
            "regime":           self.regime,
            "conviction_score": self.conviction_score,
            "size_mult":        self.size_mult,
        }
