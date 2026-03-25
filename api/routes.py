"""
FastAPI routes
──────────────
GET  /                    — Full trading terminal UI
GET  /api/candles/{tf}    — OHLCV data for chart rendering
GET  /api/stream/snapshot — One-shot full state snapshot
GET  /status              — System health
GET  /signal              — Latest strategy signal
GET  /signal/history      — Last 50 signals
GET  /market              — Full market snapshot
GET  /intelligence        — Adaptive intelligence layer
WS   /ws/stream           — Full real-time stream (price + signal + all agents)
"""
import asyncio
import logging
import time

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel


class PineRequest(BaseModel):
    code: str
    tf: str = "15m"

logger = logging.getLogger("api")


def _build_stream_payload(store, orchestrator) -> dict:
    """Aggregate all state into one payload for the WebSocket stream."""
    signal     = orchestrator.get_latest_signal() or {}
    agents     = orchestrator.get_agent_status()
    intel      = orchestrator.get_intelligence_snapshot()
    ind        = store.get_agent_output("indicators") or {}
    vol        = store.get_agent_output("volume_whale") or {}
    sent       = store.get_agent_output("sentiment") or {}
    structure  = store.get_agent_output("structure") or {}
    pattern    = store.get_agent_output("pattern") or {}

    ob = store.order_book
    ob_data = {
        "bids": [[float(b[0]), float(b[1])] for b in (ob.bids[:20] if ob else [])],
        "asks": [[float(a[0]), float(a[1])] for a in (ob.asks[:20] if ob else [])],
    }

    return {
        "price":  store.get_price(),
        "ts":     int(time.time() * 1000),
        "signal": signal,
        "agents": agents,
        "intelligence": intel,
        "market": {
            "rsi":          ind.get("rsi"),
            "rsi_state":    ind.get("rsi_state"),
            "macd":         ind.get("macd"),
            "macd_signal":  ind.get("macd_signal"),
            "macd_cross":   ind.get("macd_cross"),
            "histogram_momentum": ind.get("histogram_momentum"),
            "bias":         ind.get("bias"),
            "ema20":        ind.get("ema20"),
            "ema50":        ind.get("ema50"),
            "ema200":       ind.get("ema200"),
            "vwap":         ind.get("vwap"),
            "divergence":   ind.get("divergence"),
            "price_above_vwap": ind.get("price_above_vwap"),
            "whale":        vol.get("whale_activity"),
            "volume_spike": vol.get("volume_spike"),
            "delta":        vol.get("delta_imbalance"),
            "absorption":   vol.get("absorption"),
            "spoofing":     vol.get("spoofing"),
            "ob_imbalance": vol.get("order_book_imbalance"),
            "liquidity_zones": vol.get("liquidity_zones", []),
            "sentiment":    sent.get("overall_sentiment"),
            "fear_greed":   sent.get("fear_greed_index"),
            "high_impact":  sent.get("high_impact_event_detected"),
            "headlines":    sent.get("top_headlines", []),
            "trend_4h":     structure.get("trend_4h"),
            "trend_15m":    structure.get("trend_15m"),
            "bos":          structure.get("bos"),
            "key_support":  structure.get("key_support", []),
            "key_resistance": structure.get("key_resistance", []),
            "range":        structure.get("range"),
            "atr":          pattern.get("atr"),
            "atr_ratio":    pattern.get("atr_ratio"),
            "structure_phase": pattern.get("structure_phase"),
            "breakout_setup":  pattern.get("breakout_setup"),
            "volatility_squeeze": pattern.get("volatility_squeeze"),
        },
        "order_book": ob_data,
    }


def attach_routes(app, store, orchestrator):
    from fastapi.staticfiles import StaticFiles
    import os

    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # ── Terminal UI ───────────────────────────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    async def terminal():
        path = os.path.join(static_dir, "terminal.html")
        with open(path, "r") as f:
            return f.read()

    # ── OHLCV data for client-side chart ─────────────────────────────────
    @app.get("/api/candles/{tf}")
    async def get_candles(tf: str):
        allowed = {"5m", "15m", "4h"}
        if tf not in allowed:
            return JSONResponse({"error": f"tf must be one of {allowed}"}, status_code=400)
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No data yet"}, status_code=503)
        records = [
            {
                "t": str(idx),
                "o": float(row["open"]),
                "h": float(row["high"]),
                "l": float(row["low"]),
                "c": float(row["close"]),
                "v": float(row["volume"]),
            }
            for idx, row in df.iterrows()
        ]
        return {"tf": tf, "symbol": "BTCUSDT", "count": len(records), "data": records}

    # ── One-shot snapshot ─────────────────────────────────────────────────
    @app.get("/api/stream/snapshot")
    async def snapshot():
        return _build_stream_payload(store, orchestrator)

    # ── Status ────────────────────────────────────────────────────────────
    @app.get("/status")
    async def get_status():
        return {
            "ok": True,
            "ts": int(time.time() * 1000),
            "price": store.get_price(),
            "agents": orchestrator.get_agent_status(),
            "candles_5m":  len(store.get_candles("5m")),
            "candles_15m": len(store.get_candles("15m")),
            "candles_4h":  len(store.get_candles("4h")),
        }

    @app.get("/signal")
    async def get_signal():
        s = orchestrator.get_latest_signal()
        return s if s else {"signal": "WAIT", "reason": "Initializing"}

    @app.get("/signal/history")
    async def get_signal_history():
        return {"signals": orchestrator.get_signal_history()}

    @app.get("/market")
    async def get_market():
        return _build_stream_payload(store, orchestrator)

    @app.get("/intelligence")
    async def get_intelligence():
        return orchestrator.get_intelligence_snapshot()

    # ── Pine Script execution ─────────────────────────────────────────────
    @app.post("/api/pine/execute")
    async def pine_execute(req: PineRequest):
        from agents.pine_executor import execute as pine_run
        allowed = {"5m", "15m", "4h"}
        tf = req.tf if req.tf in allowed else "15m"
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No candle data"}, status_code=503)
        result = pine_run(req.code, df)
        return result

    # ── Chart pattern analysis ────────────────────────────────────────────
    @app.get("/api/chart-analysis/{tf}")
    async def chart_analysis(tf: str):
        allowed = {"5m", "15m", "4h"}
        if tf not in allowed:
            return JSONResponse({"error": f"tf must be one of {allowed}"}, status_code=400)
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No data yet"}, status_code=503)
        from agents.chart_pattern_engine import analyze_chart
        result = analyze_chart(df)
        result["tf"] = tf
        return result

    # ── Chart page ────────────────────────────────────────────────────────
    @app.get("/chart", response_class=HTMLResponse)
    async def chart_page():
        path = os.path.join(static_dir, "chart.html")
        with open(path, "r") as f:
            return f.read()

    # ── Full real-time WebSocket stream ───────────────────────────────────
    @app.websocket("/ws/stream")
    async def stream_ws(websocket: WebSocket):
        await websocket.accept()
        logger.info("Terminal WS client connected")
        try:
            while True:
                payload = _build_stream_payload(store, orchestrator)
                await websocket.send_json(payload)
                await asyncio.sleep(1)
        except WebSocketDisconnect:
            logger.info("Terminal WS client disconnected")
        except Exception as e:
            logger.error(f"WS stream error: {e}")
