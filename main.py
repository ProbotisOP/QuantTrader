"""
BTC Trading Terminal — Entry Point
────────────────────────────────────
1. Load historical candles (5m, 15m, 4H)
2. Start Binance WebSocket streams
3. Start FastAPI server
"""
import asyncio
import logging
import sys
import os
import time

# Load .env FIRST — before any module reads os.getenv()
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(__file__))

from data.data_store import store
from data.historical import load_all_historical, refresh_candles_loop
from data.binance_ws import start_all_streams
from api.routes import attach_routes
from backtest.api.routes import attach_backtest_routes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

app = FastAPI(title="BTC Trading Terminal")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

attach_routes(app, store)
attach_backtest_routes(app, store)


async def _paper_trading_loop():
    """Live loop: checks TP/SL every 10 s and feeds new crossover signals."""
    from agents.paper_trader import paper_trader
    from agents.volatility_derivative import analyse
    from agents.telegram_notifier import notify_signal, notify_close

    # Track closed-trade count so we can detect new closures each iteration
    _prev_closed_count = len(paper_trader.closed_trades)
    _prev_open_id      = paper_trader.open_trade.id if paper_trader.open_trade else None

    while True:
        await asyncio.sleep(10)
        try:
            price = store.get_price()
            if price <= 0:
                continue
            ts = int(time.time())

            paper_trader.on_price(price, ts)

            df = store.get_candles("15m")
            if df.empty:
                continue

            result  = analyse(df)
            signals = result.get("signals_history", [])
            params  = result.get("params", {})
            tp_pct  = params.get("tp_pct", 0.60)
            sl_pct  = params.get("sl_pct", 0.25)

            def _make_tp_sl(action: str, entry: float):
                if action == "BUY":
                    return (round(entry * (1 + tp_pct / 100), 2),
                            round(entry * (1 - sl_pct / 100), 2))
                return     (round(entry * (1 - tp_pct / 100), 2),
                            round(entry * (1 + sl_pct / 100), 2))

            # 1. New crossover detected
            if signals:
                s = signals[-1]
                if s["ts"] > paper_trader._last_sig_ts:
                    tp_live, sl_live = _make_tp_sl(s["action"], price)
                    paper_trader.on_signal(
                        signal=s["action"], price=price,
                        tp=tp_live, sl=sl_live, ts=s["ts"],
                    )
                    logger.info(f"[paper] live entry {s['action']} @ {price:.2f}  "
                                f"(crossover was at historical {s['price']:.2f})")

            # 2. Gap-fill
            cur_sig = result.get("signal", "HOLD")
            if cur_sig != "HOLD" and paper_trader.open_trade is None:
                tp_live, sl_live = _make_tp_sl(cur_sig, price)
                paper_trader.on_signal(
                    signal=cur_sig, price=price,
                    tp=tp_live, sl=sl_live,
                    ts=ts,
                )

            # ── Telegram notifications ────────────────────────────────────

            # Detect newly closed trades
            cur_closed = len(paper_trader.closed_trades)
            if cur_closed > _prev_closed_count:
                for trade in paper_trader.closed_trades[_prev_closed_count:]:
                    stats = paper_trader.get_status()["stats"]
                    logger.info(f"[telegram] sending close alert for trade #{trade.id}")
                    try:
                        await notify_close(_trade_to_dict(trade), stats, df=df)
                    except Exception as e:
                        logger.error(f"[telegram] notify_close failed: {e}")
                _prev_closed_count = cur_closed

            # Detect newly opened trade
            cur_open    = paper_trader.open_trade
            cur_open_id = cur_open.id if cur_open else None
            if cur_open_id is not None and cur_open_id != _prev_open_id:
                stats = paper_trader.get_status()["stats"]
                logger.info(f"[telegram] sending signal alert for trade #{cur_open_id}")
                try:
                    await notify_signal(_trade_to_dict(cur_open), stats, df=df)
                except Exception as e:
                    logger.error(f"[telegram] notify_signal failed: {e}")
            _prev_open_id = cur_open_id

        except Exception as exc:
            logger.error(f"[paper] loop error: {exc}")


def _trade_to_dict(trade) -> dict:
    return {
        "id":          trade.id,
        "direction":   trade.direction,
        "entry":       trade.entry,
        "tp":          trade.tp,
        "sl":          trade.sl,
        "open_ts":     trade.open_ts,
        "close_ts":    trade.close_ts,
        "close_price": trade.close_price,
        "pnl":         trade.pnl,
        "status":      trade.status,
    }


@app.on_event("startup")
async def startup():
    from agents.paper_trader import paper_trader
    from agents.volatility_derivative import analyse
    from agents.telegram_notifier import discover_chat_id, notify_startup

    logger.info("=" * 50)
    logger.info("  BTC TRADING TERMINAL  —  Starting...")
    logger.info("=" * 50)

    # Discover Telegram chat_id before anything else
    chat_id = await discover_chat_id()
    if chat_id:
        logger.info(f"[telegram] Ready — chat_id {chat_id}")
    else:
        logger.warning("[telegram] No chat_id — send your bot a message to enable notifications")

    logger.info("Loading historical OHLCV data...")
    await load_all_historical(store)
    df15 = store.get_candles("15m")
    logger.info(f"  15m candles: {len(df15)}  |  price: {df15['close'].iloc[-1]:,.2f}" if not df15.empty else "  No data")

    # Replay all historical signals
    try:
        result  = analyse(df15)
        signals = result.get("signals_history", [])
        paper_trader.replay(signals, df15)
        price = float(df15["close"].iloc[-1])
        paper_trader.on_price(price, int(time.time()))
        stats = paper_trader.get_status()["stats"]
        logger.info(
            f"[paper] replayed {len(signals)} signals → "
            f"{stats['total']} trades  "
            f"{stats['wins']}W / {stats['losses']}L  "
            f"rate={stats['success_rate']}%"
        )
        # Send startup summary to Telegram
        if chat_id:
            await notify_startup(stats)
    except Exception as exc:
        logger.error(f"[paper] startup replay error: {exc}")

    asyncio.create_task(start_all_streams())
    asyncio.create_task(refresh_candles_loop(store, interval_sec=60))
    asyncio.create_task(_paper_trading_loop())

    logger.info("  Chart at http://localhost:8080")
    logger.info("=" * 50)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False, log_level="info")
