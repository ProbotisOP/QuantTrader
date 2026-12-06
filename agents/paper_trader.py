"""
Paper Trading Engine — Volatility Derivative v3 + Confluence
────────────────────────────────────────────────────────────
- Exact sizing & risk parity with Backtester (1% base risk * conviction mult, 1x spot cap)
- Tracks both gross paper PnL and realistic live-equivalent net PnL (0.04% fee + 0.02% slip)
- Persists state atomically to charts/paper_state.json and appends closed trades to
  charts/paper_trades.jsonl so 1-2 week live forward-tests survive restarts cleanly
- Separates LIVE forward-test stats from startup REPLAY stats
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("paper_trader")

_DEFAULT_STATE_PATH   = Path(__file__).resolve().parent.parent / "charts" / "paper_state.json"
_DEFAULT_JOURNAL_PATH = Path(__file__).resolve().parent.parent / "charts" / "paper_trades.jsonl"


@dataclass
class Trade:
    id:               int
    direction:        str    # BUY | SELL
    entry:            float
    tp:               float
    sl:               float
    open_ts:          int
    qty:              float           = 1.0
    notional:         float           = 0.0
    conviction_score: int             = 0
    size_mult:        float           = 1.0
    signal_price:     float           = 0.0
    live_slip_bps:    float           = 0.0
    source:           str             = "LIVE"   # LIVE | REPLAY
    close_ts:         Optional[int]   = None
    close_price:      Optional[float] = None
    pnl:              Optional[float] = None     # gross paper PnL (USDT)
    net_pnl_est:      Optional[float] = None     # net PnL est after 0.04% fee + 0.02% slip
    est_fees:         float           = 0.0
    close_reason:     str             = ""       # TP | SL | REVERSE | MANUAL
    status:           str             = "OPEN"   # OPEN | WIN | LOSS


class PaperTrader:
    MAX_HISTORY = 500

    def __init__(
        self,
        initial_capital:    float = 10_000.0,
        risk_per_trade_pct: float = 1.0,
        max_leverage:       float = 1.0,
        est_fee_pct:        float = 0.04,
        est_slippage_pct:   float = 0.02,
        cooldown_sec:       int   = 3600,    # 4 × 15m bars post-loss cooldown
        max_daily_loss_pct: float = 2.0,
        state_path:         Optional[Path] = None,
        journal_path:       Optional[Path] = None,
        persist:            bool = True,
    ):
        self.initial_capital    = initial_capital
        self.risk_per_trade_pct = risk_per_trade_pct
        self.max_leverage       = max_leverage
        self.est_fee_rate       = est_fee_pct / 100.0
        self.est_slip_rate      = est_slippage_pct / 100.0
        self.cooldown_sec       = cooldown_sec
        self.max_daily_loss_pct = max_daily_loss_pct
        self._state_path        = Path(state_path) if state_path else _DEFAULT_STATE_PATH
        self._journal_path      = Path(journal_path) if journal_path else _DEFAULT_JOURNAL_PATH
        self._persist_enabled   = persist

        self.equity:          float           = initial_capital
        self.live_est_equity: float           = initial_capital
        self.open_trade:      Optional[Trade] = None
        self.closed_trades:   list[Trade]     = []
        self._next_id:        int             = 1
        self._last_sig_ts:    int             = 0
        self._cur_day:        int             = -1
        self._day_start_eq:   float           = initial_capital
        self._loaded_from_disk: bool          = False

        if self._persist_enabled:
            self._load_state()

    def has_persisted_state(self) -> bool:
        return self._loaded_from_disk

    # ── Protections ────────────────────────────────────────────────────────────
    def _sync_day(self, ts: int) -> None:
        day = ts // 86400
        if day != self._cur_day:
            self._cur_day = day
            self._day_start_eq = self.equity

    def is_protected(self, ts: int) -> tuple[bool, str]:
        self._sync_day(ts)
        if self.cooldown_sec > 0 and self.closed_trades:
            last = self.closed_trades[-1]
            if last.status == "LOSS" and last.close_ts is not None and (ts - last.close_ts) < self.cooldown_sec:
                return True, "cooldown"
        if self.max_daily_loss_pct > 0 and self._day_start_eq > 0:
            daily_dd = (self._day_start_eq - self.equity) / self._day_start_eq * 100.0
            if daily_dd >= self.max_daily_loss_pct:
                return True, "daily_loss_cap"
        return False, ""

    # ── Sizing (mirrors PositionManager) ──────────────────────────────────────
    def _calc_qty(self, entry: float, sl: float, size_mult: float) -> float:
        if self.equity <= 0 or entry <= 0:
            return 0.0
        sl_dist = abs(entry - sl)
        if sl_dist <= 0:
            return 0.0
        risk_usdt = self.equity * (self.risk_per_trade_pct / 100.0) * max(0.1, size_mult)
        qty_by_risk = risk_usdt / sl_dist
        max_qty = (self.equity * self.max_leverage) / entry
        return round(min(qty_by_risk, max_qty), 6)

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

        if hit_sl:
            self._close(t, t.sl, ts, "SL")
        elif hit_tp:
            self._close(t, t.tp, ts, "TP")

    # ── Public: feed a new signal ──────────────────────────────────────────────
    def on_signal(
        self,
        signal:           str,
        price:            float,
        tp:               float,
        sl:               float,
        ts:               int,
        conviction_score: int   = 0,
        size_mult:        float = 1.0,
        signal_price:     float = 0.0,
        source:           str   = "LIVE",
        enforce_guards:   bool  = True,
    ) -> Optional[Trade]:
        if signal == "HOLD" or ts <= self._last_sig_ts:
            return None
        self._last_sig_ts = ts
        self._sync_day(ts)

        t = self.open_trade
        if t and t.status == "OPEN":
            if t.direction == signal:
                self._save_state()
                return None
            self._close(t, price, ts, "REVERSE")

        if enforce_guards:
            blocked, reason = self.is_protected(ts)
            if blocked:
                logger.info(f"[PAPER] Blocked {signal} ({reason})")
                self._save_state()
                return None

        qty = self._calc_qty(price, sl, size_mult)
        if qty <= 0:
            self._save_state()
            return None

        ref_px = signal_price if signal_price > 0 else price
        slip_bps = round(
            ((price - ref_px) / ref_px * 10_000.0) if signal == "BUY" else ((ref_px - price) / ref_px * 10_000.0),
            2,
        ) if ref_px > 0 else 0.0

        trade = Trade(
            id               = self._next_id,
            direction        = signal,
            entry            = round(price, 4),
            tp               = round(tp, 4),
            sl               = round(sl, 4),
            open_ts          = ts,
            qty              = qty,
            notional         = round(price * qty, 2),
            conviction_score = conviction_score,
            size_mult        = round(size_mult, 2),
            signal_price     = round(ref_px, 4),
            live_slip_bps    = slip_bps,
            source           = source,
        )
        self._next_id += 1
        self.open_trade = trade
        self._save_state()
        logger.info(
            f"[PAPER/{source}] Open #{trade.id} {signal} @ {price:.2f}  "
            f"qty={qty:.5f} (${trade.notional:,.0f})  TP={trade.tp}  SL={trade.sl}  "
            f"conv={conviction_score}/3 ({size_mult:.2f}x)"
        )
        return trade

    # ── Replay all signals using candle bars for accurate TP/SL ───────────────
    def replay(self, signals: list[dict], df) -> None:
        """
        Replay historical signals bar-by-bar with gap-aware TP/SL and protections.
        Used ONLY when no persisted state exists on disk.
        """
        import pandas as pd

        prev_persist = self._persist_enabled
        self._persist_enabled = False
        try:
            bars = [
                (int(pd.Timestamp(ts).timestamp()), float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]))
                for ts, row in df.iterrows()
            ]
            sig_idx = 0
            for bar_ts, bar_open, bar_high, bar_low, bar_close in bars:
                self._sync_day(bar_ts)
                while sig_idx < len(signals) and signals[sig_idx]["ts"] <= bar_ts:
                    s = signals[sig_idx]
                    self.on_signal(
                        signal           = s["action"],
                        price            = float(s["price"]),
                        tp               = float(s["tp"]),
                        sl               = float(s["sl"]),
                        ts               = int(s["ts"]),
                        conviction_score = int(s.get("conviction_score", 0)),
                        size_mult        = float(s.get("size_mult", 1.0)),
                        signal_price     = float(s["price"]),
                        source           = "REPLAY",
                        enforce_guards   = True,
                    )
                    sig_idx += 1

                t = self.open_trade
                if t and t.status == "OPEN":
                    if t.direction == "BUY":
                        if bar_open <= t.sl:
                            self._close(t, bar_open, bar_ts, "SL")
                        elif bar_open >= t.tp:
                            self._close(t, bar_open, bar_ts, "TP")
                        elif bar_low <= t.sl:
                            self._close(t, t.sl, bar_ts, "SL")
                        elif bar_high >= t.tp:
                            self._close(t, t.tp, bar_ts, "TP")
                    else:
                        if bar_open >= t.sl:
                            self._close(t, bar_open, bar_ts, "SL")
                        elif bar_open <= t.tp:
                            self._close(t, bar_open, bar_ts, "TP")
                        elif bar_high >= t.sl:
                            self._close(t, t.sl, bar_ts, "SL")
                        elif bar_low <= t.tp:
                            self._close(t, t.tp, bar_ts, "TP")
        finally:
            self._persist_enabled = prev_persist
            self._save_state()

    # ── Status snapshot ────────────────────────────────────────────────────────
    def get_status(self, current_price: float = 0.0) -> dict:
        wins   = sum(1 for t in self.closed_trades if t.status == "WIN")
        losses = sum(1 for t in self.closed_trades if t.status == "LOSS")
        total  = wins + losses
        total_pnl     = round(sum(t.pnl or 0.0 for t in self.closed_trades), 2)
        total_net_est = round(sum(t.net_pnl_est or 0.0 for t in self.closed_trades), 2)

        live_closed = [t for t in self.closed_trades if t.source == "LIVE"]
        live_wins   = sum(1 for t in live_closed if t.status == "WIN")
        live_total  = len(live_closed)
        live_pnl    = round(sum(t.pnl or 0.0 for t in live_closed), 2)
        live_net    = round(sum(t.net_pnl_est or 0.0 for t in live_closed), 2)

        open_dict = None
        if self.open_trade:
            t = self.open_trade
            unreal = 0.0
            if current_price and t.status == "OPEN":
                diff = current_price - t.entry if t.direction == "BUY" else t.entry - current_price
                unreal = round(diff * t.qty, 2)
            open_dict = {**self._to_dict(t), "unrealized_pnl": unreal}

        now_ts = int(time.time())
        self._sync_day(now_ts)
        daily_dd_pct = round(
            max(0.0, (self._day_start_eq - self.equity) / self._day_start_eq * 100.0), 2
        ) if self._day_start_eq > 0 else 0.0
        protected, guard_reason = self.is_protected(now_ts)

        return {
            "open_trade":    open_dict,
            "closed_trades": [self._to_dict(t) for t in reversed(self.closed_trades[-50:])],
            "stats": {
                "total":           total,
                "wins":            wins,
                "losses":          losses,
                "success_rate":    round(wins / total * 100, 1) if total else None,
                "total_pnl":       total_pnl,
                "net_pnl_est":     total_net_est,
                "initial_capital": self.initial_capital,
                "equity":          round(self.equity, 2),
                "live_est_equity": round(self.live_est_equity, 2),
                "live_trades":     live_total,
                "live_win_rate":   round(live_wins / live_total * 100, 1) if live_total else None,
                "live_pnl":        live_pnl,
                "live_net_est":    live_net,
                "daily_dd_pct":    daily_dd_pct,
                "protected":       protected,
                "guard_reason":    guard_reason or None,
                "persisted":       self._state_path.exists(),
            },
        }

    def get_journal(self, limit: int = 200) -> list[dict]:
        """Read persisted JSONL trade journal (survives restarts)."""
        if not self._journal_path.exists():
            return [self._to_dict(t) for t in self.closed_trades[-limit:]]
        rows = []
        try:
            with open(self._journal_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        except Exception as e:
            logger.error(f"[PAPER] Failed reading journal: {e}")
        return rows[-limit:]

    # ── Manual close ───────────────────────────────────────────────────────────
    def close_now(self, price: float, ts: int = 0) -> dict | None:
        t = self.open_trade
        if not t or t.status != "OPEN":
            return None
        ts = ts or int(time.time())
        self._close(t, price, ts, "MANUAL")
        return self._to_dict(t)

    # ── Reset ──────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        """Clear all trades, reset equity to initial capital, and remove disk state."""
        self.equity           = self.initial_capital
        self.live_est_equity  = self.initial_capital
        self.open_trade       = None
        self.closed_trades    = []
        self._next_id         = 1
        self._last_sig_ts     = 0
        self._cur_day         = -1
        self._day_start_eq    = self.initial_capital
        self._loaded_from_disk = False
        if self._persist_enabled:
            for p in (self._state_path, self._journal_path):
                try:
                    if p.exists():
                        p.unlink()
                except Exception as e:
                    logger.warning(f"[PAPER] Could not delete {p}: {e}")
        logger.info("[PAPER] Reset — trade history and persisted state cleared")

    # ── Internals ──────────────────────────────────────────────────────────────
    def _close(self, t: Trade, close_price: float, ts: int, reason: str) -> None:
        raw_diff = (close_price - t.entry) if t.direction == "BUY" else (t.entry - close_price)
        gross_pnl = round(raw_diff * t.qty, 2)
        outcome = "WIN" if gross_pnl > 0 else "LOSS"

        # Realistic live-equivalent PnL estimate (0.04% taker fee/side + 0.02% slip on entry & non-TP exit)
        entry_slip = t.entry * self.est_slip_rate * t.qty
        exit_slip  = (close_price * self.est_slip_rate * t.qty) if reason != "TP" else 0.0
        est_fees   = round((t.entry + close_price) * t.qty * self.est_fee_rate, 4)
        net_est    = round(gross_pnl - est_fees - entry_slip - exit_slip, 2)

        t.close_price  = round(close_price, 4)
        t.close_ts     = ts
        t.close_reason = reason
        t.status       = outcome
        t.pnl          = gross_pnl
        t.est_fees     = est_fees
        t.net_pnl_est  = net_est

        self.equity          = round(self.equity + gross_pnl, 2)
        self.live_est_equity = round(self.live_est_equity + net_est, 2)
        self.closed_trades.append(t)
        self.open_trade = None
        if len(self.closed_trades) > self.MAX_HISTORY:
            self.closed_trades = self.closed_trades[-self.MAX_HISTORY:]

        if self._persist_enabled:
            self._append_journal(t)
            self._save_state()

        logger.info(
            f"[PAPER/{t.source}] Close #{t.id} {t.direction} @ {close_price:.2f}  "
            f"PnL={gross_pnl:+.2f} (live_est={net_est:+.2f})  eq=${self.equity:,.2f}  [{outcome}/{reason}]"
        )

    def _save_state(self) -> None:
        if not self._persist_enabled:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version":         2,
                "saved_at":        int(time.time()),
                "initial_capital": self.initial_capital,
                "equity":          self.equity,
                "live_est_equity": self.live_est_equity,
                "next_id":         self._next_id,
                "last_sig_ts":     self._last_sig_ts,
                "cur_day":         self._cur_day,
                "day_start_eq":    self._day_start_eq,
                "open_trade":      self._to_dict(self.open_trade) if self.open_trade else None,
                "closed_trades":   [self._to_dict(t) for t in self.closed_trades[-self.MAX_HISTORY:]],
            }
            tmp = self._state_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp, self._state_path)
        except Exception as e:
            logger.error(f"[PAPER] Save state failed: {e}")

    def _append_journal(self, t: Trade) -> None:
        try:
            self._journal_path.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                **self._to_dict(t),
                "equity_after":          self.equity,
                "live_est_equity_after": self.live_est_equity,
            }
            with open(self._journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            logger.error(f"[PAPER] Append journal failed: {e}")

    def _load_state(self) -> None:
        if not self._state_path.exists():
            return
        try:
            with open(self._state_path, encoding="utf-8") as f:
                data = json.load(f)
            self.initial_capital = float(data.get("initial_capital", self.initial_capital))
            self.equity          = float(data.get("equity", self.initial_capital))
            self.live_est_equity = float(data.get("live_est_equity", self.equity))
            self._next_id        = int(data.get("next_id", 1))
            self._last_sig_ts    = int(data.get("last_sig_ts", 0))
            self._cur_day        = int(data.get("cur_day", -1))
            self._day_start_eq   = float(data.get("day_start_eq", self.equity))
            ot = data.get("open_trade")
            self.open_trade = self._from_dict(ot) if ot else None
            self.closed_trades = [self._from_dict(r) for r in data.get("closed_trades", [])]
            self._loaded_from_disk = True
            logger.info(
                f"[PAPER] Restored state from disk: eq=${self.equity:,.2f} "
                f"({len(self.closed_trades)} closed, open={'#'+str(self.open_trade.id) if self.open_trade else 'none'})"
            )
        except Exception as e:
            logger.error(f"[PAPER] Failed loading persisted state (starting fresh): {e}")

    @staticmethod
    def _to_dict(t: Trade) -> dict:
        return asdict(t)

    @staticmethod
    def _from_dict(d: dict) -> Trade:
        fields = set(Trade.__dataclass_fields__.keys())
        return Trade(**{k: v for k, v in d.items() if k in fields})


# singleton
paper_trader = PaperTrader()
