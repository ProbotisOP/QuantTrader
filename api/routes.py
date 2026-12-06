"""
API routes
──────────
GET  /                    — Trading terminal (chart + Pine Script)
GET  /api/candles/{tf}    — OHLCV data  (5m | 15m | 4h)
POST /api/pine/execute    — Run Pine Script against candle data
GET  /status              — Health check
WS   /ws/stream           — Live price stream (1 msg/s)
"""
import asyncio
import logging
import time

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

logger = logging.getLogger("api")


class PineRequest(BaseModel):
    code: str
    tf: str = "15m"


class VolDerivRequest(BaseModel):
    tf:                str   = "15m"
    smooth_period:     int   = 10
    use_ema:           bool  = True
    peak_lookback:     int   = 14
    avg_period:        int   = 7
    trend_period:      int   = 50
    tp_pct:            float = 0.60   # take-profit % of entry (when use_atr_stops=False)
    sl_pct:            float = 0.25   # stop-loss   % of entry (when use_atr_stops=False)
    use_atr_stops:     bool  = True
    atr_period:        int   = 14
    tp_atr_mult:       float = 5.0
    sl_atr_mult:       float = 2.0
    use_trend_confirm: bool  = True
    max_climax_atr:    float = 2.0


def attach_routes(app, store):
    from fastapi.staticfiles import StaticFiles
    import os

    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def terminal():
        path = os.path.join(static_dir, "terminal.html")
        with open(path) as f:
            return f.read()

    @app.get("/api/candles/{tf}")
    async def get_candles(tf: str):
        if tf not in {"5m", "15m", "4h"}:
            return JSONResponse({"error": "tf must be 5m, 15m or 4h"}, status_code=400)
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No data yet"}, status_code=503)
        records = [
            {"t": int(idx.timestamp()), "o": float(r["open"]),  "h": float(r["high"]),
             "l": float(r["low"]),       "c": float(r["close"]), "v": float(r["volume"])}
            for idx, r in df.iterrows()
        ]
        return {"tf": tf, "symbol": "BTCUSDT", "count": len(records), "data": records}

    @app.get("/status")
    async def status():
        return {
            "ok": True, "ts": int(time.time() * 1000),
            "price": store.get_price(),
            "funding_rate": store.get_funding_rate(),
            "candles_5m":  len(store.get_candles("5m")),
            "candles_15m": len(store.get_candles("15m")),
            "candles_4h":  len(store.get_candles("4h")),
        }

    @app.get("/api/paper/status")
    async def paper_status():
        from agents.paper_trader import paper_trader
        return paper_trader.get_status(current_price=store.get_price())

    @app.post("/api/paper/close")
    async def paper_close():
        from agents.paper_trader import paper_trader
        price = store.get_price()
        if price <= 0:
            return JSONResponse({"error": "No live price"}, status_code=503)
        closed = paper_trader.close_now(price)
        if not closed:
            return JSONResponse({"error": "No open trade"}, status_code=400)
        return {"ok": True, "trade": closed, "closed_at": price}

    @app.post("/api/paper/reset")
    async def paper_reset():
        from agents.paper_trader import paper_trader
        paper_trader.reset()
        return {"ok": True, "message": "Trade history and persisted state cleared"}

    @app.get("/api/paper/journal")
    async def paper_journal(limit: int = 200):
        from agents.paper_trader import paper_trader
        return {
            "trades": paper_trader.get_journal(limit=limit),
            "stats":  paper_trader.get_status(current_price=store.get_price())["stats"],
        }

    @app.get("/api/telegram/status")
    async def telegram_status():
        import os
        from agents.telegram_notifier import _token, _chat_id
        tok = _token(); cid = _chat_id()
        return {
            "token_set":  bool(tok),
            "chat_id":    cid or None,
            "ready":      bool(tok and cid),
        }

    @app.post("/api/telegram/test")
    async def telegram_test():
        from agents.telegram_notifier import _send_text, _token, _chat_id
        if not _token() or not _chat_id():
            return JSONResponse({"ok": False, "error": "token or chat_id missing"}, status_code=400)
        ok = await _send_text(
            "🤖 <b>BTC Terminal — Test Message</b>\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            "✅ Telegram notifications are working!"
        )
        return {"ok": ok}

    @app.post("/api/volatility/analyse")
    async def vol_derive_analyse(req: VolDerivRequest):
        tf = req.tf if req.tf in {"5m", "15m", "4h"} else "15m"
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No candle data"}, status_code=503)
        from agents.volatility_derivative import analyse
        from agents.confluence_layer import compute_htf_trend_series, compute_taker_ratio, get_htf_spec
        res = analyse(
            df,
            smooth_period=req.smooth_period,
            use_ema=req.use_ema,
            peak_lookback=req.peak_lookback,
            avg_period=req.avg_period,
            trend_period=req.trend_period,
            tp_pct=req.tp_pct,
            sl_pct=req.sl_pct,
            use_atr_stops=req.use_atr_stops,
            atr_period=req.atr_period,
            tp_atr_mult=req.tp_atr_mult,
            sl_atr_mult=req.sl_atr_mult,
            use_trend_confirm=req.use_trend_confirm,
            max_climax_atr=req.max_climax_atr,
        )
        htf_tf, htf_sec = get_htf_spec(tf)
        htf_df = store.get_candles(htf_tf) if htf_tf in {"5m", "15m", "4h"} else None
        htf_arr = compute_htf_trend_series(htf_df, df.index, htf_seconds=htf_sec)
        tbr = compute_taker_ratio(
            df["volume"].values,
            df["taker_buy_base"].values if "taker_buy_base" in df.columns else df["volume"].values * 0.0,
        )
        res["confluence"] = {
            "htf_trend":       int(htf_arr[-1]) if len(htf_arr) else 0,
            "taker_buy_ratio": round(float(tbr[-1]), 4) if len(tbr) else 0.5,
            "funding_rate":    round(float(store.get_funding_rate()), 6),
        }
        return res

    @app.post("/api/pine/execute")
    async def pine_execute(req: PineRequest):
        tf = req.tf if req.tf in {"5m", "15m", "4h"} else "15m"
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No candle data"}, status_code=503)
        from agents.pine_executor import execute as pine_run
        return pine_run(req.code, df)

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                await websocket.send_json({
                    "price": store.get_price(),
                    "ts":    int(time.time() * 1000),
                })
                await asyncio.sleep(1)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"WS error: {e}")
