"""
Backtest API routes.

POST /api/backtest/run              — Run full backtest, return result
POST /api/backtest/run_walkforward  — Run walk-forward test
GET  /api/backtest/result           — Get last result (candles, trades, metrics)
GET  /api/backtest/status           — Running / idle / done
GET  /api/backtest/data_sources     — List available data sources

POST /api/backtest/replay/start     — Start replay from last result
POST /api/backtest/replay/pause     — Pause replay
POST /api/backtest/replay/resume    — Resume replay
POST /api/backtest/replay/stop      — Stop replay
POST /api/backtest/replay/speed     — Set replay speed
GET  /api/backtest/replay/status    — Replay state snapshot
WS   /ws/backtest/replay            — Stream replay bars
"""
from __future__ import annotations
import asyncio
import logging
import time
from typing import Optional

import json
import queue as thread_queue
import threading

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from backtest.config import BacktestConfig
from backtest.replay.replayer import replayer

logger = logging.getLogger("backtest.api")

# Holds last completed BacktestResult
_last_result = None


def _store_default_tf(store) -> str:
    """Fall back to the configured signal timeframe, not a hard-coded 15m."""
    from config import config
    return (config.SIGNAL_TIMEFRAME if store.knows(config.SIGNAL_TIMEFRAME)
            else (store.timeframes[0] if store.timeframes else "15m"))


# ── Request models ─────────────────────────────────────────────────────────────

class RunRequest(BaseModel):
    # Data source
    data_source:   str   = "binance"    # "binance" | "csv" | "store"
    csv_url:       str   = ""           # path or URL if data_source=="csv"
    symbol:        str   = "BTCUSDT"
    timeframe:     str   = "15m"
    limit:         int   = 1000

    # Capital & risk
    initial_capital:     float = 10_000.0
    risk_per_trade_pct:  float = 1.0
    fee_pct:             float = 0.04
    slippage_pct:        float = 0.02

    # Strategy
    smooth_period: int   = 10
    use_ema:       bool  = True
    peak_lookback: int   = 14
    avg_period:    int   = 7
    trend_period:  int   = 50
    tp_pct:        float = 0.60
    sl_pct:        float = 0.25

    # Walk-forward
    walk_forward:  bool  = False
    train_bars:    int   = 700
    test_bars:     int   = 300
    step_bars:     int   = 150

    replay_speed:  float = 10.0


class SpeedRequest(BaseModel):
    speed: float = 10.0


class SeekRequest(BaseModel):
    bar_index: int = 0


# ── Route attachment ───────────────────────────────────────────────────────────

def attach_backtest_routes(app, store) -> None:
    import os
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import HTMLResponse

    backtest_static = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "static", "backtest"
    )
    if os.path.isdir(backtest_static):
        app.mount("/backtest", StaticFiles(directory=backtest_static, html=True), name="backtest_ui")

    @app.get("/backtest-app", response_class=HTMLResponse, include_in_schema=False)
    async def backtest_app_redirect():
        return '<meta http-equiv="refresh" content="0; url=/backtest/index.html">'

    @app.post("/api/backtest/run")
    async def run_backtest(req: RunRequest):
        global _last_result
        try:
            df = await _load_data(req, store)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        from backtest.data.feed import df_to_candles, CandleFeed
        from backtest.engine.backtester import Backtester

        cfg = _make_config(req)
        candles = df_to_candles(df)
        feed    = CandleFeed(candles)

        bt = Backtester(cfg)
        result = await asyncio.get_event_loop().run_in_executor(None, bt.run, feed)
        _last_result = result

        # Pre-load into replayer (don't start automatically)
        replayer.stop()
        replayer.load(result)

        return _result_to_response(result)

    @app.post("/api/backtest/run_stream")
    async def run_backtest_stream(req: RunRequest):
        """
        Same as /run but streams Server-Sent Events so the UI can show
        real percentage progress while data is downloading and bars are processed.

        Event format:  data: {"stage": "...", "pct": 0-100, "msg": "...", ...}
        Final event:   data: {"stage": "done", "pct": 100, "result": {...}}
        Error event:   data: {"stage": "error", "pct": 0, "msg": "...", "error": "..."}
        """
        event_q: thread_queue.Queue = thread_queue.Queue()

        def _run_sync():
            global _last_result
            try:
                # ── Stage 1: load data ───────────────────────────────────────
                event_q.put({"stage": "downloading", "pct": 5,
                              "msg": f"Fetching {req.limit:,} × {req.timeframe} candles from {req.data_source}…"})

                if req.data_source == "csv":
                    if not req.csv_url:
                        raise ValueError("csv_url is required when data_source='csv'")
                    from backtest.data.loader import load_csv
                    df = load_csv(req.csv_url)
                elif req.data_source == "store":
                    df = store.get_candles(req.timeframe if store.knows(req.timeframe)
                                           else _store_default_tf(store))
                    if df.empty:
                        raise RuntimeError("No in-memory candles. Wait for the live system to load data first.")
                else:
                    from backtest.data.loader import load_binance
                    df = load_binance(req.symbol, req.timeframe, req.limit, use_cache=True)

                n = len(df)
                event_q.put({"stage": "loaded", "pct": 25,
                              "msg": f"Loaded {n:,} bars — preparing backtest engine…"})

                # ── Stage 2: backtest ────────────────────────────────────────
                from backtest.data.feed import df_to_candles, CandleFeed
                from backtest.engine.backtester import Backtester

                candles = df_to_candles(df)
                feed    = CandleFeed(candles)
                total   = len(candles)
                cfg     = _make_config(req)
                bt      = Backtester(cfg)

                last_emitted_pct = [25]

                def on_bar(candle, trade, _step=[0]):
                    _step[0] += 1
                    pct = 25 + int(_step[0] / max(total, 1) * 65)
                    if pct >= last_emitted_pct[0] + 3 or _step[0] == total:
                        last_emitted_pct[0] = pct
                        event_q.put({
                            "stage": "backtesting",
                            "pct":   pct,
                            "msg":   f"Processing bar {_step[0]:,} / {total:,}…",
                            "bar":   _step[0],
                            "total": total,
                        })

                result = bt.run(feed, on_bar=on_bar)

                # ── Stage 3: metrics + finalise ──────────────────────────────
                event_q.put({"stage": "metrics", "pct": 93,
                              "msg": "Computing performance metrics…"})

                _last_result = result
                replayer.stop()
                replayer.load(result)

                t  = result.metrics.get("total_trades", 0)
                wr = result.metrics.get("win_rate_pct", 0)
                event_q.put({
                    "stage":  "done",
                    "pct":    100,
                    "msg":    f"Done — {t} trades · {wr:.1f}% win rate",
                    "result": _result_to_response(result),
                })

            except Exception as exc:
                event_q.put({"stage": "error", "pct": 0,
                              "msg": str(exc), "error": str(exc)})
            finally:
                event_q.put(None)   # sentinel

        threading.Thread(target=_run_sync, daemon=True).start()

        async def generate():
            loop = asyncio.get_event_loop()
            while True:
                try:
                    item = await loop.run_in_executor(None, lambda: event_q.get(timeout=60))
                    if item is None:
                        break
                    yield f"data: {json.dumps(item)}\n\n"
                    if item.get("stage") in ("done", "error"):
                        break
                except Exception:
                    break

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/backtest/run_walkforward")
    async def run_walkforward(req: RunRequest):
        global _last_result
        req.walk_forward = True
        try:
            df = await _load_data(req, store)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

        from backtest.data.feed import df_to_candles
        from backtest.engine.backtester import run_walk_forward

        cfg     = _make_config(req)
        candles = df_to_candles(df)
        result  = await asyncio.get_event_loop().run_in_executor(
            None, run_walk_forward, cfg, candles
        )
        _last_result = result
        replayer.stop()
        replayer.load(result)

        return _result_to_response(result)

    @app.get("/api/backtest/result")
    async def get_result():
        if _last_result is None:
            return JSONResponse({"error": "No backtest run yet"}, status_code=404)
        return _result_to_response(_last_result)

    @app.get("/api/backtest/status")
    async def backtest_status():
        return {
            "has_result": _last_result is not None,
            "replay":     replayer.status(),
            "ts":         int(time.time() * 1000),
        }

    # ── Monte Carlo ────────────────────────────────────────────────────────────

    class MCRequest(BaseModel):
        n_sims:          int   = 10_000
        fat_tail_alpha:  float = 2.5    # Pareto shape — lower = fatter tail
        fat_tail_scale:  float = 0.05   # extra-slippage as fraction of SL size
        ruin_threshold:  float = 0.30   # drawdown % that counts as "ruin"
        tp_pct:          float = 0.60
        sl_pct:          float = 0.25

    @app.post("/api/backtest/montecarlo")
    async def run_montecarlo(req: MCRequest):
        if _last_result is None:
            return JSONResponse({"error": "Run a backtest first"}, status_code=400)

        trades = _last_result.trades
        if len(trades) < 5:
            return JSONResponse({"error": f"Need ≥ 5 closed trades, got {len(trades)}"}, status_code=400)

        from agents.monte_carlo_engine import run as mc_run
        mc = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: mc_run(
                trades           = trades,
                initial_capital  = _last_result.config.initial_capital,
                n_sims           = req.n_sims,
                tp_pct           = req.tp_pct,
                sl_pct           = req.sl_pct,
                ruin_threshold   = req.ruin_threshold,
                fat_tail_alpha   = req.fat_tail_alpha,
                fat_tail_scale   = req.fat_tail_scale,
            )
        )
        return mc.to_dict()

    @app.get("/api/backtest/data_sources")
    async def data_sources():
        return {
            "sources": [
                {"id": "binance", "label": "Binance REST API (live)"},
                {"id": "store",   "label": "Current in-memory candles"},
                {"id": "csv",     "label": "CSV file path or URL"},
            ]
        }

    # ── Replay controls ────────────────────────────────────────────────────────

    @app.post("/api/backtest/replay/start")
    async def replay_start():
        if _last_result is None:
            return JSONResponse({"error": "No result to replay"}, status_code=400)
        replayer.load(_last_result)
        replayer.start()
        return {"ok": True, "state": replayer.state}

    @app.post("/api/backtest/replay/pause")
    async def replay_pause():
        replayer.pause()
        return {"ok": True, "state": replayer.state}

    @app.post("/api/backtest/replay/resume")
    async def replay_resume():
        replayer.resume()
        return {"ok": True, "state": replayer.state}

    @app.post("/api/backtest/replay/stop")
    async def replay_stop():
        replayer.stop()
        return {"ok": True, "state": replayer.state}

    @app.post("/api/backtest/replay/speed")
    async def replay_speed(req: SpeedRequest):
        replayer.set_speed(req.speed)
        return {"ok": True, "speed": replayer._speed}

    @app.post("/api/backtest/replay/seek")
    async def replay_seek(req: SeekRequest):
        replayer.seek(req.bar_index)
        return {"ok": True, "bar_index": replayer._current_bar}

    @app.get("/api/backtest/replay/status")
    async def replay_status_ep():
        return replayer.status()

    @app.websocket("/ws/backtest/replay")
    async def ws_replay(websocket: WebSocket):
        await websocket.accept()
        q = replayer.subscribe()
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=30.0)
                    await websocket.send_json(msg)
                    if msg.get("type") == "done":
                        break
                except asyncio.TimeoutError:
                    # keepalive ping
                    await websocket.send_json({"type": "ping", "ts": int(time.time() * 1000)})
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.error(f"[backtest ws] {e}")
        finally:
            replayer.unsubscribe(q)


# ── Helpers ────────────────────────────────────────────────────────────────────

async def _load_data(req: RunRequest, store):
    """Load OHLCV data according to req.data_source."""
    loop = asyncio.get_event_loop()

    if req.data_source == "store":
        df = store.get_candles(req.timeframe if store.knows(req.timeframe)
                               else _store_default_tf(store))
        if df.empty:
            raise RuntimeError("No in-memory candles. Wait for the live system to load data first.")
        return df

    if req.data_source == "csv":
        if not req.csv_url:
            raise ValueError("csv_url must be provided when data_source='csv'")
        from backtest.data.loader import load_csv
        return await loop.run_in_executor(None, load_csv, req.csv_url)

    # Default: Binance
    from backtest.data.loader import load_binance
    return await loop.run_in_executor(
        None,
        lambda: load_binance(
            symbol    = req.symbol,
            tf        = req.timeframe,
            limit     = req.limit,
            use_cache = True,
        )
    )


def _make_config(req: RunRequest) -> BacktestConfig:
    return BacktestConfig(
        initial_capital    = req.initial_capital,
        risk_per_trade_pct = req.risk_per_trade_pct,
        fee_pct            = req.fee_pct,
        slippage_pct       = req.slippage_pct,
        smooth_period      = req.smooth_period,
        use_ema            = req.use_ema,
        peak_lookback      = req.peak_lookback,
        avg_period         = req.avg_period,
        trend_period       = req.trend_period,
        tp_pct             = req.tp_pct,
        sl_pct             = req.sl_pct,
        walk_forward       = req.walk_forward,
        train_bars         = req.train_bars,
        test_bars          = req.test_bars,
        step_bars          = req.step_bars,
        symbol             = req.symbol,
        timeframe          = req.timeframe,
        replay_speed       = req.replay_speed,
    )


def _result_to_response(result) -> dict:
    return {
        "metrics":      result.metrics,
        "trades":       result.trades[-200:],          # last 200 trades
        "equity_curve": result.equity_curve,
        "candles":      result.candles,
        "signals":      result.signals,
        "walk_forward_windows": result.walk_forward_windows,
        "config": {
            "symbol":           result.config.symbol,
            "timeframe":        result.config.timeframe,
            "initial_capital":  result.config.initial_capital,
            "tp_pct":           result.config.tp_pct,
            "sl_pct":           result.config.sl_pct,
            "walk_forward":     result.config.walk_forward,
        },
    }
