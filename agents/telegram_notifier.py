"""
Telegram Notifier
─────────────────
Sends structured trade alerts to a Telegram bot.

Messages sent:
  • New signal  — when a trade is opened
  • Trade result — when a trade closes (WIN / LOSS)
  • Chart image  — mini candlestick + EMA50 + entry/TP/SL overlay

Setup:
  1. Set TELEGRAM_BOT_TOKEN in .env
  2. Send your bot any message (e.g. "hi") ONCE before starting the server
     → the server auto-discovers your chat_id on startup
"""
from __future__ import annotations
import asyncio
import io
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
import numpy as np

logger = logging.getLogger("telegram")

# ── Config ────────────────────────────────────────────────────────────────────
# Re-read from environment each call via _token()/_chat_id() so that values
# set after module import (e.g. by dotenv loaded in main.py startup) are seen.
def _token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "")

def _chat_id() -> str:
    return os.getenv("TELEGRAM_CHAT_ID", "")

_BASE = "https://api.telegram.org/bot"

# ── Chat-ID auto-discovery ────────────────────────────────────────────────────

async def discover_chat_id() -> str:
    """
    Fetch the most recent message to the bot and extract the sender's chat_id.
    Call once at startup. Returns the chat_id string, or "" on failure.
    """
    if _chat_id():
        logger.info(f"[telegram] Using chat_id from env: {_chat_id()}")
        return _chat_id()
    tok = _token()
    if not tok:
        logger.warning("[telegram] BOT_TOKEN not set — notifications disabled")
        return ""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{_BASE}{tok}/getUpdates", params={"limit": 10})
            data = r.json()
            if not data.get("ok") or not data.get("result"):
                logger.warning("[telegram] No messages found. Send your bot any message first.")
                return ""
            for update in reversed(data["result"]):
                msg = update.get("message") or update.get("channel_post")
                if msg:
                    cid = str(msg["chat"]["id"])
                    logger.info(f"[telegram] Discovered chat_id: {cid}")
                    _persist_chat_id(cid)
                    os.environ["TELEGRAM_CHAT_ID"] = cid   # update in-process env
                    return cid
    except Exception as e:
        logger.error(f"[telegram] discover_chat_id error: {e}")
    return ""


def _persist_chat_id(chat_id: str) -> None:
    """Write TELEGRAM_CHAT_ID back into .env so it's remembered."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    try:
        with open(env_path) as f:
            lines = f.readlines()
        with open(env_path, "w") as f:
            for line in lines:
                if line.startswith("TELEGRAM_CHAT_ID="):
                    f.write(f"TELEGRAM_CHAT_ID={chat_id}\n")
                else:
                    f.write(line)
    except Exception:
        pass


# ── Low-level send helpers ────────────────────────────────────────────────────

async def _send_text(text: str, parse_mode: str = "HTML") -> bool:
    tok = _token(); cid = _chat_id()
    if not tok or not cid:
        logger.warning(f"[telegram] skip send — token={bool(tok)} chat_id={bool(cid)}")
        return False
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(
                f"{_BASE}{tok}/sendMessage",
                json={"chat_id": cid, "text": text,
                      "parse_mode": parse_mode, "disable_web_page_preview": True},
            )
            data = r.json()
            if not data.get("ok"):
                logger.warning(f"[telegram] sendMessage failed: {r.text[:200]}")
            else:
                logger.info("[telegram] message sent OK")
            return bool(data.get("ok"))
    except Exception as e:
        logger.error(f"[telegram] send_text error: {e}")
        return False


async def _send_photo(image_bytes: bytes, caption: str = "") -> bool:
    tok = _token(); cid = _chat_id()
    if not tok or not cid:
        return False
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            r = await client.post(
                f"{_BASE}{tok}/sendPhoto",
                data={"chat_id": cid, "caption": caption, "parse_mode": "HTML"},
                files={"photo": ("chart.png", image_bytes, "image/png")},
            )
            data = r.json()
            if not data.get("ok"):
                logger.warning(f"[telegram] sendPhoto failed: {r.text[:200]}")
            else:
                logger.info("[telegram] photo sent OK")
            return bool(data.get("ok"))
    except Exception as e:
        logger.error(f"[telegram] send_photo error: {e}")
        return False


# ── Chart generator ───────────────────────────────────────────────────────────

def _build_chart(df, entry: float, tp: float, sl: float,
                 direction: str, closed_at: Optional[float] = None) -> Optional[bytes]:
    """
    Generate a 800×400 candlestick chart (last 60 bars) with:
      - EMA50 line
      - Entry horizontal line
      - TP / SL horizontal lines
      - Close marker if trade is closed
    Returns PNG bytes or None on failure.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.ticker import FuncFormatter

        tail = min(60, len(df))
        dft = df.iloc[-tail:].copy()
        idx = np.arange(len(dft))

        # EMA50
        closes = dft["close"].values.astype(float)
        ema50 = _ema_fast(closes, 50)

        # ── Figure ───────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="#7d8590"); ax.spines[:].set_color("#30363d")

        # Candles
        for i, (_, row) in enumerate(dft.iterrows()):
            color = "#3fb950" if row["close"] >= row["open"] else "#f85149"
            ax.plot([i, i], [row["low"], row["high"]], color=color, linewidth=0.8)
            ax.add_patch(Rectangle(
                (i - 0.35, min(row["open"], row["close"])),
                0.7, abs(row["close"] - row["open"]) or 0.5,
                color=color, zorder=2,
            ))

        # EMA50
        valid = ~np.isnan(ema50)
        if valid.any():
            ax.plot(idx[valid], ema50[valid], color="#d29922",
                    linewidth=1.2, label="EMA50", zorder=3, linestyle="--")

        # Entry / TP / SL lines
        ax.axhline(entry, color="#58a6ff", linewidth=1.2, linestyle="-",  label=f"Entry  ${entry:,.2f}")
        ax.axhline(tp,    color="#3fb950", linewidth=1.0, linestyle="--", label=f"TP     ${tp:,.2f}")
        ax.axhline(sl,    color="#f85149", linewidth=1.0, linestyle="--", label=f"SL     ${sl:,.2f}")

        if closed_at is not None:
            ax.axhline(closed_at, color="#bc8cff", linewidth=1.2,
                       linestyle="-.", label=f"Closed ${closed_at:,.2f}")

        # Direction arrow on entry bar (rightmost bar)
        arrow_y = dft["low"].iloc[-1] * 0.9995 if direction == "BUY" else dft["high"].iloc[-1] * 1.0005
        ax.annotate(
            "▲ BUY" if direction == "BUY" else "▼ SELL",
            xy=(len(dft) - 1, arrow_y),
            fontsize=9, color="#58a6ff", ha="center", fontweight="bold",
        )

        ax.legend(loc="upper left", fontsize=7.5, facecolor="#161b22",
                  edgecolor="#30363d", labelcolor="#e6edf3")
        ax.set_title(f"BTCUSDT 15m  •  {direction}  •  {'OPEN' if closed_at is None else 'CLOSED'}",
                     color="#e6edf3", fontsize=11, pad=8)
        ax.set_xlim(-1, len(dft))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.tick_params(axis="x", labelbottom=False)
        plt.tight_layout(pad=1.0)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        logger.error(f"[telegram] chart build error: {e}")
        return None


def _ema_fast(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src); out = np.full(n, np.nan)
    if n < length: return out
    k = 2.0 / (length + 1)
    out[length - 1] = float(np.nanmean(src[:length]))
    for i in range(length, n):
        out[i] = src[i] * k + out[i - 1] * (1 - k)
    return out


# ── Public notification functions ─────────────────────────────────────────────

async def notify_signal(trade: dict, stats: dict, df=None) -> None:
    """
    Send a new-signal alert with chart image.
    trade = paper_trader._to_dict(t)
    stats = paper_trader.get_status()["stats"]
    """
    if not _chat_id():
        return

    direction = trade["direction"]
    entry     = trade["entry"]
    tp        = trade["tp"]
    sl        = trade["sl"]
    ts        = datetime.fromtimestamp(trade["open_ts"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pct_tp    = abs(tp - entry) / entry * 100
    pct_sl    = abs(sl - entry) / entry * 100

    emoji  = "🟢" if direction == "BUY" else "🔴"
    arrow  = "📈" if direction == "BUY" else "📉"

    text = (
        f"{emoji} <b>NEW TRADE — {direction}</b>  #{trade['id']}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{arrow} <b>Symbol:</b>   BTCUSDT  |  15m\n"
        f"⏰ <b>Time:</b>     {ts}\n"
        f"💰 <b>Entry:</b>    <code>${entry:,.2f}</code>\n"
        f"🎯 <b>TP:</b>       <code>${tp:,.2f}</code>  (+{pct_tp:.2f}%)\n"
        f"🛡 <b>SL:</b>       <code>${sl:,.2f}</code>  (-{pct_sl:.2f}%)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Strategy:</b> Volatility Derivative v2\n"
        f"🏷 <b>Regime:</b>   Expansion crossover\n"
        f"📈 <b>Trades:</b>   {stats.get('total', 0)} total  "
        f"({stats.get('wins', 0)}W / {stats.get('losses', 0)}L)"
    )

    if df is not None:
        chart = _build_chart(df, entry, tp, sl, direction)
        if chart:
            await _send_photo(chart, caption=text)
            return

    await _send_text(text)


async def notify_close(trade: dict, stats: dict, df=None) -> None:
    """
    Send a trade-closed result alert.
    trade = paper_trader._to_dict(t)   (already closed)
    stats = paper_trader.get_status()["stats"]
    """
    if not _chat_id():
        return

    direction   = trade["direction"]
    entry       = trade["entry"]
    close_price = trade["close_price"]
    pnl         = trade["pnl"] or 0.0
    outcome     = trade["status"]   # WIN | LOSS

    open_dt  = datetime.fromtimestamp(trade["open_ts"],  tz=timezone.utc)
    close_dt = datetime.fromtimestamp(trade["close_ts"], tz=timezone.utc)
    duration_min = int((trade["close_ts"] - trade["open_ts"]) / 60)
    dur_str  = f"{duration_min // 60}h {duration_min % 60}m" if duration_min >= 60 else f"{duration_min}m"

    win_rate = stats.get("success_rate")
    wr_str   = f"{win_rate:.1f}%" if win_rate is not None else "—"
    total_pnl = stats.get("total_pnl", 0.0)

    emoji   = "✅" if outcome == "WIN" else "❌"
    pnl_str = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
    tpnl_str = f"+${total_pnl:,.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):,.2f}"

    text = (
        f"{emoji} <b>TRADE CLOSED — {outcome}</b>  #{trade['id']}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🔀 <b>Direction:</b>  {direction}\n"
        f"💰 <b>Entry:</b>      <code>${entry:,.2f}</code>\n"
        f"🏁 <b>Exit:</b>       <code>${close_price:,.2f}</code>\n"
        f"💵 <b>PnL:</b>        <b>{pnl_str}</b>\n"
        f"⏱ <b>Duration:</b>  {dur_str}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Session stats</b>\n"
        f"   Trades:    {stats.get('total', 0)}  "
        f"({stats.get('wins', 0)}W / {stats.get('losses', 0)}L)\n"
        f"   Win rate:  {wr_str}\n"
        f"   Total PnL: <b>{tpnl_str}</b>"
    )

    if df is not None:
        chart = _build_chart(df, entry, trade["tp"], trade["sl"],
                             direction, closed_at=close_price)
        if chart:
            await _send_photo(chart, caption=text)
            return

    await _send_text(text)


async def notify_startup(stats: dict) -> None:
    """Send a startup summary after replay."""
    if not _chat_id():
        return
    total    = stats.get("total", 0)
    wins     = stats.get("wins", 0)
    losses   = stats.get("losses", 0)
    wr       = stats.get("success_rate")
    wr_str   = f"{wr:.1f}%" if wr is not None else "—"
    pnl      = stats.get("total_pnl", 0.0)
    pnl_str  = f"+${pnl:,.2f}" if pnl >= 0 else f"-${abs(pnl):,.2f}"
    ts       = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    text = (
        f"🤖 <b>BTC Trading Terminal — Online</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⏰ {ts}\n"
        f"📊 Symbol: BTCUSDT  |  15m\n"
        f"🔁 Strategy: Volatility Derivative v2\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📈 <b>Historical replay</b>\n"
        f"   Trades:   {total}  ({wins}W / {losses}L)\n"
        f"   Win rate: {wr_str}\n"
        f"   PnL:      <b>{pnl_str}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"✅ Live monitoring active — signals will be sent here."
    )
    await _send_text(text)
