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
    max_leverage:        float = 1.0
    fee_pct:             float = 0.0
    slippage_pct:        float = 0.0
    force_refresh:       bool  = False

    # Strategy
    smooth_period:     int   = 10
    use_ema:           bool  = True
    peak_lookback:     int   = 14
    avg_period:        int   = 7
    trend_period:      int   = 50
    tp_pct:            float = 0.60
    sl_pct:            float = 0.25
    use_atr_stops:     bool  = True
    atr_period:        int   = 14
    tp_atr_mult:       float = 5.0
    sl_atr_mult:       float = 2.0
    use_trend_confirm:     bool  = True
    max_climax_atr:        float = 2.0

    # Confluence & protections
    use_htf_filter:        bool  = True
    use_conviction_sizing: bool  = True
    use_funding_guard:     bool  = False
    cooldown_bars:         int   = 4
    max_daily_loss_pct:    float = 2.0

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
        htf_df, funding_s = await _load_confluence_data(req, df, store)

        bt = Backtester(cfg)
        result = await asyncio.get_event_loop().run_in_executor(
            None, lambda: bt.run(feed, htf_df=htf_df, funding_series=funding_s)
        )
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
        main_loop = asyncio.get_running_loop()

        def _sync_replayer(res):
            replayer.stop()
            replayer.load(res)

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
                    df = store.get_candles(req.timeframe if req.timeframe in {"5m","15m","4h"} else "15m")
                    if df.empty:
                        raise RuntimeError("No in-memory candles. Wait for the live system to load data first.")
                else:
                    from backtest.data.loader import load_binance
                    df = load_binance(
                        req.symbol,
                        req.timeframe,
                        req.limit,
                        use_cache=True,
                        force_refresh=req.force_refresh,
                    )

                n = len(df)
                event_q.put({"stage": "loaded", "pct": 20,
                              "msg": f"Loaded {n:,} bars — loading HTF & funding confluence…"})
                htf_df, funding_s = _load_confluence_sync(req, df, store)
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
                    if pct >= last_emitted_pct[0] + 5 or _step[0] == total:
                        last_emitted_pct[0] = pct
                        event_q.put({
                            "stage": "backtesting",
                            "pct":   pct,
                            "msg":   f"Processing bar {_step[0]:,} / {total:,}…",
                            "bar":   _step[0],
                            "total": total,
                        })

                result = bt.run(feed, on_bar=on_bar, htf_df=htf_df, funding_series=funding_s)

                # ── Stage 3: metrics + finalise ──────────────────────────────
                event_q.put({"stage": "metrics", "pct": 93,
                              "msg": "Computing performance metrics…"})

                _last_result = result
                main_loop.call_soon_threadsafe(_sync_replayer, result)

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
        htf_df, funding_s = await _load_confluence_data(req, df, store)
        try:
            result = await asyncio.get_event_loop().run_in_executor(
                None, lambda: run_walk_forward(cfg, candles, htf_df=htf_df, funding_series=funding_s)
            )
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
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
        n_sims:          int             = 10_000
        fat_tail_alpha:  float           = 2.5    # Pareto shape — lower = fatter tail
        fat_tail_scale:  float           = 0.05   # extra-slippage as fraction of SL size
        ruin_threshold:  float           = 0.30   # drawdown % that counts as "ruin"
        tp_pct:          Optional[float] = None
        sl_pct:          Optional[float] = None

    @app.post("/api/backtest/montecarlo")
    async def run_montecarlo(req: MCRequest):
        if _last_result is None:
            return JSONResponse({"error": "Run a backtest first"}, status_code=400)

        trades = _last_result.trades
        if len(trades) < 5:
            return JSONResponse({"error": f"Need ≥ 5 closed trades, got {len(trades)}"}, status_code=400)

        tp_pct = req.tp_pct if req.tp_pct is not None else _last_result.config.tp_pct
        sl_pct = req.sl_pct if req.sl_pct is not None else _last_result.config.sl_pct

        from agents.monte_carlo_engine import run as mc_run
        mc = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: mc_run(
                trades           = trades,
                initial_capital  = _last_result.config.initial_capital,
                n_sims           = req.n_sims,
                tp_pct           = tp_pct,
                sl_pct           = sl_pct,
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
        df = store.get_candles(req.timeframe if req.timeframe in {"5m", "15m", "4h"} else "15m")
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
            symbol        = req.symbol,
            tf            = req.timeframe,
            limit         = req.limit,
            use_cache     = True,
            force_refresh = req.force_refresh,
        )
    )


def _load_confluence_sync(req: RunRequest, df, store):
    """Best-effort load of higher-timeframe OHLCV + Binance Futures funding rate."""
    htf_df = None
    funding_s = None
    if not (req.use_htf_filter or req.use_conviction_sizing or req.use_funding_guard):
        return None, None
    try:
        from agents.confluence_layer import get_htf_spec
        from backtest.data.loader import load_binance, load_binance_funding, _TF_MS

        htf_tf, htf_sec = get_htf_spec(req.timeframe)
        if htf_tf:
            if req.data_source == "store" and htf_tf in {"5m", "15m", "4h"}:
                htf_df = store.get_candles(htf_tf)
            elif req.data_source == "binance":
                base_ms = _TF_MS.get(req.timeframe, 900_000)
                ratio = max(1, (htf_sec * 1000) // base_ms)
                htf_limit = min(1500, max(200, int(len(df) / ratio) + 120))
                htf_df = load_binance(
                    symbol        = req.symbol,
                    tf            = htf_tf,
                    limit         = htf_limit,
                    use_cache     = True,
                    force_refresh = req.force_refresh,
                )
        if req.data_source == "binance" and not df.empty:
            start_ms = int(df.index[0].timestamp() * 1000)
            end_ms   = int(df.index[-1].timestamp() * 1000)
            funding_s = load_binance_funding(
                symbol        = req.symbol,
                start_ms      = start_ms,
                end_ms        = end_ms,
                use_cache     = True,
                force_refresh = req.force_refresh,
            )
    except Exception as e:
        logger.warning(f"[backtest] Confluence data fetch skipped: {e}")
    return htf_df, funding_s


async def _load_confluence_data(req: RunRequest, df, store):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _load_confluence_sync, req, df, store)


def _make_config(req: RunRequest) -> BacktestConfig:
    return BacktestConfig(
        initial_capital       = req.initial_capital,
        risk_per_trade_pct    = req.risk_per_trade_pct,
        max_leverage          = req.max_leverage,
        fee_pct               = req.fee_pct,
        slippage_pct          = req.slippage_pct,
        force_refresh         = req.force_refresh,
        smooth_period         = req.smooth_period,
        use_ema               = req.use_ema,
        peak_lookback         = req.peak_lookback,
        avg_period            = req.avg_period,
        trend_period          = req.trend_period,
        tp_pct                = req.tp_pct,
        sl_pct                = req.sl_pct,
        use_atr_stops         = req.use_atr_stops,
        atr_period            = req.atr_period,
        tp_atr_mult           = req.tp_atr_mult,
        sl_atr_mult           = req.sl_atr_mult,
        use_trend_confirm     = req.use_trend_confirm,
        max_climax_atr        = req.max_climax_atr,
        use_htf_filter        = req.use_htf_filter,
        use_conviction_sizing = req.use_conviction_sizing,
        use_funding_guard     = req.use_funding_guard,
        cooldown_bars         = req.cooldown_bars,
        max_daily_loss_pct    = req.max_daily_loss_pct,
        walk_forward          = req.walk_forward,
        train_bars            = req.train_bars,
        test_bars             = req.test_bars,
        step_bars             = req.step_bars,
        symbol                = req.symbol,
        timeframe             = req.timeframe,
        replay_speed          = req.replay_speed,
    )


def _result_to_response(result) -> dict:
    return {
        "metrics":      result.metrics,
        "trades":       result.trades,
        "equity_curve": result.equity_curve,
        "candles":      result.candles,
        "signals":      result.signals,
        "walk_forward_windows": result.walk_forward_windows,
        "config": {
            "symbol":                result.config.symbol,
            "timeframe":             result.config.timeframe,
            "initial_capital":       result.config.initial_capital,
            "risk_per_trade_pct":    result.config.risk_per_trade_pct,
            "max_leverage":          result.config.max_leverage,
            "fee_pct":               result.config.fee_pct,
            "slippage_pct":          result.config.slippage_pct,
            "tp_pct":                result.config.tp_pct,
            "sl_pct":                result.config.sl_pct,
            "use_atr_stops":         result.config.use_atr_stops,
            "atr_period":            result.config.atr_period,
            "tp_atr_mult":           result.config.tp_atr_mult,
            "sl_atr_mult":           result.config.sl_atr_mult,
            "use_trend_confirm":     result.config.use_trend_confirm,
            "max_climax_atr":        result.config.max_climax_atr,
            "use_htf_filter":        result.config.use_htf_filter,
            "use_conviction_sizing": result.config.use_conviction_sizing,
            "use_funding_guard":     result.config.use_funding_guard,
            "cooldown_bars":         result.config.cooldown_bars,
            "max_daily_loss_pct":    result.config.max_daily_loss_pct,
            "walk_forward":          result.config.walk_forward,
        },
    }
