"""
Paper Trading Engine — Volatility Derivative Strategy
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("paper_trader")


@dataclass
class Trade:
    id:          int
    direction:   str    # BUY | SELL
    entry:       float
    tp:          float
    sl:          float
    open_ts:     int
    close_ts:    Optional[int]   = None
    close_price: Optional[float] = None
    pnl:         Optional[float] = None
    status:      str = "OPEN"   # OPEN | WIN | LOSS


class PaperTrader:
    MAX_HISTORY = 200

    def __init__(self):
        self.open_trade:    Optional[Trade] = None
        self.closed_trades: list[Trade]     = []
        self._next_id:      int             = 1
        self._last_sig_ts:  int             = 0

    # ── Public: feed price tick every N seconds ───────────────────────────────
    def on_price(self, price: float, ts: int = 0) -> None:
        t = self.open_trade
        if not t or t.status != "OPEN":
            return
        ts = ts or int(time.time())

        hit_tp = (t.direction == "BUY"  and price >= t.tp) or \
                 (t.direction == "SELL" and price <= t.tp)
        hit_sl = (t.direction == "BUY"  and price <= t.sl) or \
                 (t.direction == "SELL" and price >= t.sl)

        if hit_tp:
            self._close(t, t.tp, ts, "WIN")
        elif hit_sl:
            self._close(t, t.sl, ts, "LOSS")

    # ── Public: feed a new signal ──────────────────────────────────────────────
    def on_signal(self, signal: str, price: float, tp: float, sl: float, ts: int) -> None:
        if signal == "HOLD" or ts <= self._last_sig_ts:
            return
        self._last_sig_ts = ts

        t = self.open_trade
        if t and t.status == "OPEN":
            if t.direction == signal:
                return                         # same direction already open
            # Reverse signal — force-close at market (counts as loss if not profitable)
            pnl_if_closed = price - t.entry if t.direction == "BUY" else t.entry - price
            outcome = "WIN" if pnl_if_closed > 0 else "LOSS"
            self._close(t, price, ts, outcome)

        trade = Trade(
            id=self._next_id, direction=signal,
            entry=price, tp=tp, sl=sl, open_ts=ts,
        )
        self._next_id += 1
        self.open_trade = trade
        logger.info(f"[PAPER] Open  #{trade.id} {signal} @ {price:.2f}  TP={tp}  SL={sl}")

    # ── Replay all signals using candle bars for accurate TP/SL ───────────────
    def replay(self, signals: list[dict], df) -> None:
        """
        Replay signals against OHLCV candle data so TP/SL are checked
        bar-by-bar rather than resolved at the next signal's price.
        """
        import pandas as pd
        bars = [(int(pd.Timestamp(ts).timestamp()), row['high'], row['low'], row['close'])
                for ts, row in df.iterrows()]

        sig_idx = 0
        for bar_ts, bar_high, bar_low, bar_close in bars:
            # Check if this bar triggers the next signal
            while sig_idx < len(signals) and signals[sig_idx]['ts'] <= bar_ts:
                s = signals[sig_idx]
                self.on_signal(s['action'], s['price'], s['tp'], s['sl'], s['ts'])
                sig_idx += 1

            # Check TP/SL against this bar's range
            t = self.open_trade
            if t and t.status == "OPEN":
                if t.direction == "BUY":
                    if bar_low <= t.sl:
                        self._close(t, t.sl, bar_ts, "LOSS")
                    elif bar_high >= t.tp:
                        self._close(t, t.tp, bar_ts, "WIN")
                else:  # SELL
                    if bar_high >= t.sl:
                        self._close(t, t.sl, bar_ts, "LOSS")
                    elif bar_low <= t.tp:
                        self._close(t, t.tp, bar_ts, "WIN")

    # ── Status snapshot ────────────────────────────────────────────────────────
    def get_status(self, current_price: float = 0.0) -> dict:
        wins   = sum(1 for t in self.closed_trades if t.status == "WIN")
        losses = sum(1 for t in self.closed_trades if t.status == "LOSS")
        total  = wins + losses
        total_pnl = round(sum(t.pnl for t in self.closed_trades if t.pnl is not None), 2)

        open_dict = None
        if self.open_trade:
            t = self.open_trade
            unreal = 0.0
            if current_price and t.status == "OPEN":
                unreal = current_price - t.entry if t.direction == "BUY" else t.entry - current_price
                unreal = round(unreal, 2)
            open_dict = {**self._to_dict(t), "unrealized_pnl": unreal}

        return {
            "open_trade":    open_dict,
            "closed_trades": [self._to_dict(t) for t in reversed(self.closed_trades[-30:])],
            "stats": {
                "total":        total,
                "wins":         wins,
                "losses":       losses,
                "success_rate": round(wins / total * 100, 1) if total else None,
                "total_pnl":    total_pnl,
            },
        }

    # ── Manual close ───────────────────────────────────────────────────────────
    def close_now(self, price: float, ts: int = 0) -> dict | None:
        """Force-close the open trade at the given price. Returns the closed trade dict."""
        t = self.open_trade
        if not t or t.status != "OPEN":
            return None
        ts = ts or int(time.time())
        pnl_if_closed = price - t.entry if t.direction == "BUY" else t.entry - price
        outcome = "WIN" if pnl_if_closed > 0 else "LOSS"
        self._close(t, price, ts, outcome)
        return self._to_dict(t)

    # ── Reset ──────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        """Clear all trades and reset state to factory-fresh."""
        self.open_trade    = None
        self.closed_trades = []
        self._next_id      = 1
        self._last_sig_ts  = 0
        logger.info("[PAPER] Reset — all trade history cleared")

    # ── Internals ──────────────────────────────────────────────────────────────
    def _close(self, t: Trade, close_price: float, ts: int, outcome: str) -> None:
        t.close_price = close_price
        t.close_ts    = ts
        t.status      = outcome
        t.pnl         = round(
            close_price - t.entry if t.direction == "BUY" else t.entry - close_price, 2
        )
        self.closed_trades.append(t)
        self.open_trade = None
        if len(self.closed_trades) > self.MAX_HISTORY:
            self.closed_trades = self.closed_trades[-self.MAX_HISTORY:]
        logger.info(f"[PAPER] Close #{t.id} {t.direction} @ {close_price:.2f}  PnL={t.pnl}  [{outcome}]")

    @staticmethod
    def _to_dict(t: Trade) -> dict:
        return {
            "id": t.id, "direction": t.direction,
            "entry": t.entry, "tp": t.tp, "sl": t.sl,
            "open_ts": t.open_ts, "close_ts": t.close_ts,
            "close_price": t.close_price, "pnl": t.pnl, "status": t.status,
        }


# singleton
paper_trader = PaperTrader()
