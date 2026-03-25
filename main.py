"""
BTC AI Trading System — Entry Point
─────────────────────────────────────
Boot sequence:
  1. Load historical candles (15m + 4H)
  2. Start Binance WebSocket streams
  3. Start all agents
  4. Start FastAPI server
"""
import asyncio
import logging
import sys
import os

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from config import config
from data.data_store import store
from data.historical import load_all_historical, refresh_candles_loop
from data.binance_ws import start_all_streams
from orchestrator.agent_orchestrator import AgentOrchestrator
from api.routes import attach_routes

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ──────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="BTC AI Trading System",
    description="Multi-agent real-time BTC/USDT trading intelligence",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = AgentOrchestrator(store)
attach_routes(app, store, orchestrator)


# ──────────────────────────────────────────────────────────────────────────────
# Startup
# ──────────────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    logger.info("=" * 60)
    logger.info("  BTC AI TRADING SYSTEM  —  Starting...")
    logger.info("=" * 60)

    # Step 1: Load historical data before anything else
    logger.info("Step 1: Loading historical OHLCV data...")
    await load_all_historical(store)

    # Verify data loaded
    df15 = store.get_candles("15m")
    df4h = store.get_candles("4h")
    logger.info(f"  ✓ 15m candles: {len(df15)} | 4H candles: {len(df4h)}")
    logger.info(f"  ✓ Latest 15m close: {df15['close'].iloc[-1]:,.2f}" if not df15.empty else "  ✗ No 15m data")

    # Step 2: Start WebSocket streams (background)
    logger.info("Step 2: Starting Binance WebSocket streams...")
    asyncio.create_task(start_all_streams())

    # Step 3: Periodic candle refresh
    asyncio.create_task(refresh_candles_loop(store, interval_sec=60))

    # Step 4: Start agents
    logger.info("Step 3: Starting agent orchestrator...")
    asyncio.create_task(orchestrator.start())

    logger.info("=" * 60)
    logger.info("  System ready. API at http://localhost:8080")
    logger.info("  Endpoints:")
    logger.info("    GET  /status        — System health")
    logger.info("    GET  /signal        — Latest trade signal")
    logger.info("    GET  /signal/history — Signal history")
    logger.info("    GET  /market        — Full market snapshot")
    logger.info("    GET  /chart         — Interactive chart (HTML)")
    logger.info("    WS   /ws/price      — Live price stream")
    logger.info("=" * 60)


# ──────────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        log_level="info",
    )
