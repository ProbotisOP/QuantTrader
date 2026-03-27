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

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(__file__))

from data.data_store import store
from data.historical import load_all_historical, refresh_candles_loop
from data.binance_ws import start_all_streams
from api.routes import attach_routes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

app = FastAPI(title="BTC Trading Terminal")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

attach_routes(app, store)


async def _paper_trading_loop():
    """Live loop: checks TP/SL every 10 s and feeds new crossover signals."""
    from agents.paper_trader import paper_trader
    from agents.volatility_derivative import analyse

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

            # 1. Feed the latest crossover signal (handles new crossovers)
            if signals:
                s = signals[-1]
                paper_trader.on_signal(
                    signal=s["action"], price=s["price"],
                    tp=s["tp"], sl=s["sl"], ts=s["ts"],
                )

            # 2. Gap-fill: if no open trade but signal is active, re-enter at
            #    live price so a trade that closed (TP/SL) gets replaced while
            #    the signal condition is still valid.
            cur_sig = result.get("signal", "HOLD")
            if cur_sig != "HOLD" and paper_trader.open_trade is None:
                tp_price = result.get("tp")
                sl_price = result.get("sl")
                if tp_price and sl_price:
                    paper_trader.on_signal(
                        signal=cur_sig, price=price,
                        tp=tp_price, sl=sl_price,
                        ts=ts,   # fresh wall-clock ts always passes the guard
                    )

        except Exception as exc:
            logger.error(f"[paper] loop error: {exc}")


@app.on_event("startup")
async def startup():
    from agents.paper_trader import paper_trader
    from agents.volatility_derivative import analyse

    logger.info("=" * 50)
    logger.info("  BTC TRADING TERMINAL  —  Starting...")
    logger.info("=" * 50)

    logger.info("Loading historical OHLCV data...")
    await load_all_historical(store)
    df15 = store.get_candles("15m")
    logger.info(f"  15m candles: {len(df15)}  |  price: {df15['close'].iloc[-1]:,.2f}" if not df15.empty else "  No data")

    # Replay all historical signals NOW — before serving any requests
    # so the UI shows trades immediately on first page load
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
    except Exception as exc:
        logger.error(f"[paper] startup replay error: {exc}")

    asyncio.create_task(start_all_streams())
    asyncio.create_task(refresh_candles_loop(store, interval_sec=60))
    asyncio.create_task(_paper_trading_loop())

    logger.info("  Chart at http://localhost:8080")
    logger.info("=" * 50)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=False, log_level="info")
