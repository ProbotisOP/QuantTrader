"""
Paper Trading Engine.

Mirrors the backtest engine's accounting so that paper results and backtest
results are comparable. Specifically:

* fees and slippage are charged on both legs — a paper fill at exactly the TP
  price with no costs is not a simulation of anything
* WIN/LOSS is decided by net PnL after costs, so ``win_rate`` means "trades that
  made money", not "trades whose target was touched"
* every trade carries an exit reason (TP / SL / REVERSE / MANUAL) and a stable
  UUID, so the history is auditable
* signals are de-duplicated by the **bar** that produced them, never by wall
  clock. Stamping a signal with ``time.time()`` permanently poisoned the
  de-duplication watermark: candle timestamps are always in the past, so after
  one wall-clock signal every genuine crossover was silently discarded.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("paper_trader")

JOURNAL_DIR = Path(__file__).parent.parent / "trades"


@dataclass
class Trade:
    id:            int
    uid:           str
    direction:     str            # BUY | SELL
    entry:         float          # realised fill, after slippage
    tp:            float
    sl:            float
    qty:           float
    open_ts:       int            # when the position was opened
    signal_ts:     int            # bar that produced the signal
    requested:     float          # price the signal asked for, before slippage
    entry_fee:     float = 0.0
    entry_slippage: float = 0.0
    regime:        str = ""
    strategy:      str = ""
    close_ts:      Optional[int]   = None
    close_price:   Optional[float] = None
    exit_fee:      float = 0.0
    exit_slippage: float = 0.0
    pnl:           Optional[float] = None   # net of all costs
    pnl_pct:       Optional[float] = None
    status:        str = "OPEN"    # OPEN | WIN | LOSS
    close_reason:  str = ""        # TP | SL | REVERSE | MANUAL

    def to_dict(self) -> dict:
        return asdict(self)


class PaperTrader:
    """
    One open position at a time, costed like the backtester.

    ``max_history`` bounds memory, but statistics are kept on a running basis so
    that trimming the visible list cannot silently reset the win rate — which is
    what the old fixed-size list did once 200 trades had accumulated.
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        risk_per_trade_pct: float = 1.0,
        max_leverage: float = 1.0,
        fee_pct: float = 0.04,
        slippage_pct: float = 0.02,
        max_history: int = 500,
        journal: bool = True,
    ):
        self.initial_capital = initial_capital
        self.equity = initial_capital
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_leverage = max_leverage
        self.fee_pct = fee_pct / 100.0
        self.slippage_pct = slippage_pct / 100.0
        self.max_history = max_history
        self.journal = journal

        self.open_trade: Optional[Trade] = None
        self.closed_trades: list[Trade] = []
        self._next_id = 1
        # Watermark is a CANDLE timestamp, never wall clock. See module docstring.
        self._last_sig_ts = 0
        # Running totals, immune to history trimming.
        self._stats = {"total": 0, "wins": 0, "losses": 0, "pnl": 0.0,
                       "fees": 0.0, "slippage": 0.0,
                       "by_reason": {}}

    # ── Sizing ────────────────────────────────────────────────────────────────

    def _size(self, entry: float, sl: float) -> float:
        risk_usdt = self.equity * (self.risk_per_trade_pct / 100.0)
        distance = abs(entry - sl)
        if distance <= 0 or entry <= 0:
            return 0.0
        qty = risk_usdt / distance
        cap = self.equity * self.max_leverage / entry
        return min(qty, cap)

    # ── Price ticks ───────────────────────────────────────────────────────────

    def on_price(self, price: float, ts: int = 0) -> Optional[Trade]:
        """
        Resolve TP/SL against a live tick.

        A tick that has already passed the level fills at the tick, not at the
        level: the old engine closed at exactly ``t.tp`` however far price had
        gapped, which quietly assumed a fill that may not have existed.
        """
        t = self.open_trade
        if not t or t.status != "OPEN" or price <= 0:
            return None
        ts = ts or int(time.time())

        if t.direction == "BUY":
            if price <= t.sl:
                return self._close(t, min(price, t.sl), ts, "SL")
            if price >= t.tp:
                return self._close(t, max(price, t.tp), ts, "TP")
        else:
            if price >= t.sl:
                return self._close(t, max(price, t.sl), ts, "SL")
            if price <= t.tp:
                return self._close(t, min(price, t.tp), ts, "TP")
        return None

    # ── Signals ───────────────────────────────────────────────────────────────

    def on_signal(
        self,
        signal:    str,
        price:     float,
        tp:        Optional[float] = None,
        sl:        Optional[float] = None,
        ts:        int = 0,
        signal_ts: Optional[int] = None,
        regime:    str = "",
        strategy:  str = "",
        tp_pct:    Optional[float] = None,
        sl_pct:    Optional[float] = None,
    ) -> Optional[Trade]:
        """
        Act on a confirmed signal.

        ``signal_ts`` identifies the bar that produced it and is what
        de-duplication keys on. Callers must pass a candle timestamp; passing
        wall clock re-opens the bug described in the module docstring, where a
        rising watermark blocks every later candle-stamped signal.

        Prefer ``tp_pct``/``sl_pct`` over absolute ``tp``/``sl``. Percentages are
        applied to the *realised fill*, which is what keeps the configured
        risk:reward intact after slippage moves the entry — the same rule
        ``PositionManager.open_position`` follows, so paper and backtest results
        stay comparable. Anchoring absolute levels to the pre-slippage signal
        price instead drifts the true R:R by roughly the slippage fraction.
        """
        if signal not in ("BUY", "SELL") or price <= 0:
            return None

        bar_ts = int(signal_ts if signal_ts is not None else ts)
        if bar_ts <= self._last_sig_ts:
            return None                      # already acted on this bar
        self._last_sig_ts = bar_ts

        t = self.open_trade
        if t and t.status == "OPEN":
            if t.direction == signal:
                return None                  # same direction already held
            self._close(t, price, ts, "REVERSE")

        slip = price * self.slippage_pct
        entry = price + slip if signal == "BUY" else price - slip

        if tp_pct is not None and sl_pct is not None:
            if signal == "BUY":
                tp = entry * (1 + tp_pct / 100)
                sl = entry * (1 - sl_pct / 100)
            else:
                tp = entry * (1 - tp_pct / 100)
                sl = entry * (1 + sl_pct / 100)
        if tp is None or sl is None:
            logger.warning("[PAPER] refusing to open: no TP/SL supplied")
            return None

        # Size from the unrounded levels, then round only for storage — the same
        # order PositionManager uses. Rounding before sizing makes the two
        # engines disagree on quantity for an identical trade.
        qty = self._size(entry, float(sl))
        if qty <= 0:
            logger.warning("[PAPER] refusing to open: qty=%s entry=%s sl=%s",
                           qty, entry, sl)
            return None

        trade = Trade(
            id=self._next_id, uid=uuid.uuid4().hex[:12],
            direction=signal, entry=round(entry, 4),
            tp=round(float(tp), 4), sl=round(float(sl), 4),
            qty=round(qty, 8), open_ts=int(ts), signal_ts=bar_ts,
            requested=round(price, 4),
            entry_fee=round(entry * qty * self.fee_pct, 6),
            entry_slippage=round(slip * qty, 6),
            regime=regime, strategy=strategy,
        )
        self._next_id += 1
        self.open_trade = trade
        logger.info("[PAPER] open #%d %s %s @ %.2f qty=%.6f TP=%s SL=%s",
                    trade.id, trade.uid, signal, entry, qty, tp, sl)
        self._write_journal(trade, event="OPEN")
        return trade

    # ── Manual close ──────────────────────────────────────────────────────────

    def close_now(self, price: float, ts: int = 0) -> Optional[dict]:
        t = self.open_trade
        if not t or t.status != "OPEN":
            return None
        closed = self._close(t, price, ts or int(time.time()), "MANUAL")
        return closed.to_dict() if closed else None

    # ── Replay ────────────────────────────────────────────────────────────────

    def replay(self, signals: list[dict], df) -> None:
        """
        Replay historical signals bar by bar so TP/SL resolve against real
        candle ranges rather than against the next signal's price.

        Same ambiguity policy as the backtester: a bar containing both levels
        counts as a stop. Choosing the favourable side here would make the
        dashboard's opening statistics flattering and wrong.
        """
        import pandas as pd

        if df is None or len(df) == 0:
            return
        bars = [
            (int(pd.Timestamp(ts).timestamp()),
             float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]))
            for ts, r in df.iterrows()
        ]
        pending = sorted(signals, key=lambda s: s["ts"])
        i = 0
        for bar_ts, _o, hi, lo, _c in bars:
            while i < len(pending) and int(pending[i]["ts"]) <= bar_ts:
                s = pending[i]
                self.on_signal(
                    signal=s["action"], price=float(s["price"]),
                    tp=s.get("tp"), sl=s.get("sl"), ts=int(s["ts"]),
                    signal_ts=int(s.get("signal_ts") or s["ts"]),
                    regime=s.get("regime", ""),
                    strategy=s.get("strategy", ""),
                    tp_pct=s.get("tp_pct"), sl_pct=s.get("sl_pct"),
                )
                i += 1

            t = self.open_trade
            if not t or t.status != "OPEN":
                continue
            if t.direction == "BUY":
                if lo <= t.sl:
                    self._close(t, t.sl, bar_ts, "SL")
                elif hi >= t.tp:
                    self._close(t, t.tp, bar_ts, "TP")
            else:
                if hi >= t.sl:
                    self._close(t, t.sl, bar_ts, "SL")
                elif lo <= t.tp:
                    self._close(t, t.tp, bar_ts, "TP")

    # ── Status ────────────────────────────────────────────────────────────────

    def get_status(self, current_price: float = 0.0) -> dict:
        s = self._stats
        total = s["total"]
        open_dict = None
        if self.open_trade:
            t = self.open_trade
            unreal = 0.0
            if current_price and t.status == "OPEN":
                raw = ((current_price - t.entry) if t.direction == "BUY"
                       else (t.entry - current_price)) * t.qty
                unreal = round(raw - t.entry_fee, 2)
            open_dict = {**t.to_dict(), "unrealized_pnl": unreal}

        return {
            "open_trade": open_dict,
            "closed_trades": [t.to_dict() for t in reversed(self.closed_trades[-30:])],
            "stats": {
                "total":         total,
                "wins":          s["wins"],
                "losses":        s["losses"],
                "success_rate":  round(s["wins"] / total * 100, 1) if total else None,
                "total_pnl":     round(s["pnl"], 2),
                "total_fees":    round(s["fees"], 4),
                "total_slippage": round(s["slippage"], 4),
                "equity":        round(self.equity, 2),
                "return_pct":    round(
                    (self.equity - self.initial_capital) / self.initial_capital * 100, 2),
                "exits_by_reason": dict(s["by_reason"]),
                # Kept visible so nobody reads the trade list as the full record.
                "history_shown":  len(self.closed_trades),
                "history_capped": total > len(self.closed_trades),
            },
        }

    def reset(self) -> None:
        self.open_trade = None
        self.closed_trades = []
        self._next_id = 1
        self._last_sig_ts = 0
        self.equity = self.initial_capital
        self._stats = {"total": 0, "wins": 0, "losses": 0, "pnl": 0.0,
                       "fees": 0.0, "slippage": 0.0, "by_reason": {}}
        logger.info("[PAPER] reset - all trade history cleared")

    # ── Internals ─────────────────────────────────────────────────────────────

    def _close(self, t: Trade, price: float, ts: int, reason: str) -> Trade:
        slip = price * self.slippage_pct
        close_price = price - slip if t.direction == "BUY" else price + slip
        exit_fee = close_price * t.qty * self.fee_pct
        gross = ((close_price - t.entry) if t.direction == "BUY"
                 else (t.entry - close_price)) * t.qty
        net = gross - t.entry_fee - exit_fee
        notional = t.entry * t.qty

        t.close_ts = int(ts)
        t.close_price = round(close_price, 4)
        t.exit_fee = round(exit_fee, 6)
        t.exit_slippage = round(slip * t.qty, 6)
        t.pnl = round(net, 6)
        t.pnl_pct = round(net / notional * 100, 4) if notional > 0 else 0.0
        t.close_reason = reason
        t.status = "WIN" if net > 0 else "LOSS"

        self.equity += net
        s = self._stats
        s["total"] += 1
        s["wins" if t.status == "WIN" else "losses"] += 1
        s["pnl"] += net
        s["fees"] += t.entry_fee + t.exit_fee
        s["slippage"] += t.entry_slippage + t.exit_slippage
        s["by_reason"][reason] = s["by_reason"].get(reason, 0) + 1

        self.closed_trades.append(t)
        if len(self.closed_trades) > self.max_history:
            self.closed_trades = self.closed_trades[-self.max_history:]
        self.open_trade = None

        logger.info("[PAPER] close #%d %s %s @ %.2f pnl=%.4f [%s/%s]",
                    t.id, t.uid, t.direction, close_price, net, t.status, reason)
        self._write_journal(t, event="CLOSE")
        return t

    def _write_journal(self, t: Trade, event: str) -> None:
        """
        Append-only JSONL journal, one file per UTC day.

        Trades were previously in-memory only, so every restart destroyed the
        record and no result could be reproduced or audited afterwards.
        """
        if not self.journal:
            return
        try:
            day = time.strftime("%Y-%m-%d", time.gmtime(t.open_ts or time.time()))
            path = JOURNAL_DIR / day
            path.mkdir(parents=True, exist_ok=True)
            with open(path / "trades.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": event, "logged_at": int(time.time()),
                                    **t.to_dict()}) + "\n")
        except OSError as exc:
            # Journalling must never take the trading loop down, but it must not
            # fail silently either — a swallowed error here means a missing audit
            # trail nobody notices.
            logger.error("[PAPER] journal write failed for #%s: %s", t.id, exc)


# singleton used by the live app
paper_trader = PaperTrader()
