"""
API routes
──────────
GET  /                    — Trading terminal (chart + Pine Script)
GET  /api/candles/{tf}    — OHLCV data  (5m | 15m | 4h)
GET  /api/edge            — What the statistical gate says about the next trade
GET  /api/pine/token      — Ephemeral token for the bundled terminal (loopback only)
POST /api/pine/execute    — Run Pine Script against candle data (token required)
GET  /status              — Health check
WS   /ws/stream           — Live price stream (1 msg/s)
"""
import asyncio
import logging
import secrets
import time

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

logger = logging.getLogger("api")

# One LiveGate per (strategy, timeframe, geometry, trials). The gate caches its
# measurement per closed bar, so reusing the instance across requests is what
# keeps /api/edge from re-labelling thousands of bars on every poll.
_GATES: dict[tuple, object] = {}

# Fallback credential for POST /api/pine/execute, minted once per process.
#
# The endpoint compiles and runs a user-supplied program, so it needs a
# credential even on a laptop: without one, *any* web page the operator visits
# can POST to 127.0.0.1:8080 from their browser and get code execution — that is
# F2 in AUDIT.md, and "the port is only bound to localhost" does not stop it.
# With a token the forged request fails, because a cross-origin page cannot read
# the token (see ``config.CORS_ORIGINS``: no wildcard, so the browser refuses to
# hand the response body to the attacker's script).
#
# The honest limit of an ephemeral token: another *process* on the same machine
# can fetch it from /api/pine/token. Set QT_PINE_API_TOKEN to close that, and
# note that a non-loopback bind refuses to run Pine at all without one.
_EPHEMERAL_PINE_TOKEN = secrets.token_urlsafe(32)

# Loopback peers, spelled every way a socket reports them. ``::ffff:127.0.0.1``
# is what a dual-stack listener sees from an IPv4 client.
_LOOPBACK_PEERS = frozenset({"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"})


def _is_loopback_peer(request: Request) -> bool:
    """
    Whether this request came from this machine, judged by the socket.

    Deliberately not derived from ``config.BIND_HOST``: the Docker image starts
    ``uvicorn --host 0.0.0.0`` directly, so the configured bind address can say
    loopback while the listener is on every interface. The peer address cannot
    disagree with reality — a proxy could forward one, but no forwarded header is
    trusted here, so the worst case is refusing a legitimate reverse-proxied
    caller, who then needs QT_PINE_API_TOKEN like any other remote client.
    """
    host = (request.client.host if request.client else "") or ""
    return host in _LOOPBACK_PEERS or host.startswith("127.")


def _pine_auth_error(config, request: Request) -> JSONResponse | None:
    """
    ``None`` when this request may run Pine, otherwise the refusal to return.

    Fails closed in both directions: an unconfigured deployment refuses every
    non-local caller rather than falling back to the ephemeral token, and a
    missing or wrong token is refused rather than warned about.
    """
    configured = config.PINE_API_TOKEN
    if not configured and not (config.BIND_IS_LOOPBACK and _is_loopback_peer(request)):
        logger.warning("pine execution refused: no QT_PINE_API_TOKEN and the "
                       "request is not local (bind=%s)", config.BIND_HOST)
        return JSONResponse(
            {"error": "Pine execution is disabled for non-local callers. Set "
                      "QT_PINE_API_TOKEN and send it as "
                      "'Authorization: Bearer <token>'."},
            status_code=503,
        )
    expected = configured or _EPHEMERAL_PINE_TOKEN
    header = request.headers.get("authorization", "")
    presented = (header[7:].strip() if header[:7].lower() == "bearer "
                 else request.headers.get("x-pine-token", ""))
    # compare_digest still short-circuits on length, which leaks only the length
    # of a secret the caller chose — not of the one being guessed.
    if not presented or not secrets.compare_digest(presented, expected):
        logger.warning("pine execution refused: bad or missing token")
        return JSONResponse(
            {"error": "Unauthorized: POST /api/pine/execute needs a bearer "
                      "token. The bundled terminal fetches one from "
                      "/api/pine/token; other clients must send the "
                      "QT_PINE_API_TOKEN value."},
            status_code=401,
        )
    return None


class PineRequest(BaseModel):
    code: str
    tf: str = "15m"


class VolDerivRequest(BaseModel):
    tf:            str   = "15m"
    smooth_period: int   = 10
    use_ema:       bool  = True
    peak_lookback: int   = 14
    avg_period:    int   = 7
    trend_period:  int   = 50
    tp_pct:        float = 0.60   # take-profit % of entry
    sl_pct:        float = 0.25   # stop-loss   % of entry


def attach_routes(app, store):
    from fastapi.staticfiles import StaticFiles
    import os

    from config import config
    from timeutils import epoch_seconds

    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    def _valid_tf(tf: str) -> bool:
        return store.knows(tf)

    @app.get("/", response_class=HTMLResponse)
    async def terminal():
        path = os.path.join(static_dir, "terminal.html")
        # Explicit encoding: the default is locale-dependent, so on Windows this
        # decoded UTF-8 box-drawing characters as cp1252 and served mojibake.
        with open(path, encoding="utf-8") as f:
            return f.read()

    @app.get("/api/config")
    async def get_config():
        """What the server is actually configured to trade."""
        return {
            "symbol": config.SYMBOL,
            "timeframes": list(config.TIMEFRAMES),
            "signal_timeframe": config.SIGNAL_TIMEFRAME,
            "strategy": config.STRATEGY,
            "tp_pct": config.TP_PCT,
            "sl_pct": config.SL_PCT,
            "fee_pct": config.FEE_PCT,
            "slippage_pct": config.SLIPPAGE_PCT,
            "risk_per_trade_pct": config.RISK_PER_TRADE_PCT,
            "max_leverage": config.MAX_LEVERAGE,
            "max_holding_bars": config.MAX_HOLDING_BARS,
            "paper_trading": config.PAPER_TRADING,
        }

    @app.get("/api/candles/{tf}")
    async def get_candles(tf: str):
        if not _valid_tf(tf):
            return JSONResponse(
                {"error": f"tf must be one of {list(store.timeframes)}"},
                status_code=400,
            )
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No data yet"}, status_code=503)
        # Vectorised: the old row-by-row iterrows() loop rebuilt every record on
        # every request.
        idx = epoch_seconds(df.index).tolist()
        records = [
            {"t": t, "o": o, "h": h, "l": l, "c": c, "v": v}
            for t, o, h, l, c, v in zip(
                idx,
                df["open"].tolist(), df["high"].tolist(), df["low"].tolist(),
                df["close"].tolist(), df["volume"].tolist(),
            )
        ]
        return {"tf": tf, "symbol": config.SYMBOL,
                "count": len(records), "data": records}

    @app.get("/status")
    async def status():
        health = store.health()
        return {
            "ok": not health["stale"],
            "ts": int(time.time() * 1000),
            "symbol": config.SYMBOL,
            "signal_timeframe": config.SIGNAL_TIMEFRAME,
            "price": health["price"],
            "price_age_sec": health["price_age_sec"],
            "stale": health["stale"],
            "candles": {tf: info["bars"] for tf, info in health["timeframes"].items()},
        }

    @app.get("/health")
    async def health():
        """Liveness plus feed detail — separate from /status for probes."""
        h = store.health()
        return JSONResponse(h, status_code=200 if not h["stale"] else 503)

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
        return {"ok": True, "message": "Trade history cleared"}

    @app.get("/api/edge")
    async def edge(tf: str = "", mode: str = "", sl_sigma: float = 0.0,
                   rr: float = 0.0, trials: int = 0, side: str = "BUY"):
        """
        What the gate says about the configured strategy, right now.

        The same measurement the trading loop uses before a fill, exposed so the
        numbers are visible instead of only appearing in a log line when a signal
        is refused. Query parameters override the configured geometry, which is
        how the terminal can price alternative brackets against identical bars.
        """
        from agents.paper_trader import paper_trader
        from backtest.strategy import build
        from quant.costs import CostModel
        from quant.gate import Geometry, LiveGate
        from quant.plan import RiskLimits

        timeframe = tf if _valid_tf(tf) else config.SIGNAL_TIMEFRAME
        df = store.get_candles(timeframe)
        if df.empty:
            return JSONResponse({"error": "No candle data"}, status_code=503)
        price = store.get_price() or float(df["close"].iloc[-1])
        if side.upper() not in ("BUY", "SELL"):
            return JSONResponse({"error": "side must be BUY or SELL"},
                                status_code=400)
        geom = Geometry(
            mode=(mode or config.BARRIER_MODE).lower(),
            sl_sigma=sl_sigma or config.SL_SIGMA,
            rr=rr or config.TARGET_RR,
            sl_pct=config.SL_PCT,
            tp_pct=config.TP_PCT,
            sigma_length=config.SIGMA_LENGTH,
            max_bars=config.MAX_HOLDING_BARS,
        )
        if geom.mode not in ("sigma", "fixed"):
            return JSONResponse({"error": "mode must be sigma or fixed"},
                                status_code=400)
        key = (config.STRATEGY, timeframe, geom.key(), int(trials))
        gate = _GATES.get(key)
        if gate is None:
            gate = _GATES[key] = LiveGate(
                geometry=geom,
                cost=CostModel(fee_pct=config.FEE_PCT,
                               slippage_pct=config.SLIPPAGE_PCT),
                limits=RiskLimits(risk_pct=config.RISK_PER_TRADE_PCT,
                                  max_leverage=config.MAX_LEVERAGE),
                timeframe=timeframe,
                n_trials=trials or config.EDGE_TRIALS,
                require_edge=config.REQUIRE_POSITIVE_EV,
            )
        strat = build(config.STRATEGY)
        signals = strat.generate(df, last_bar_closed=True)
        decision = gate.evaluate(side.upper(), price, df, signals,
                                 equity=paper_trader.equity)
        return {"symbol": config.SYMBOL, "timeframe": timeframe,
                "strategy": f"{strat.name}/v{strat.version}",
                "price": price, "side": side.upper(),
                "require_positive_ev": config.REQUIRE_POSITIVE_EV,
                "signals": len(signals),
                "explain": decision.lines(),
                **decision.to_dict()}

    @app.get("/api/telegram/status")
    async def telegram_status():
        import os
        from agents.telegram_notifier import _token, _chat_id, circuit_status
        tok = _token(); cid = _chat_id()
        return {
            "token_set":  bool(tok),
            "chat_id":    cid or None,
            "ready":      bool(tok and cid),
            # Surfaced so a notifier that has gone quiet is visible rather than
            # just silently not sending.
            "delivery":   circuit_status(),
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
        tf = req.tf if _valid_tf(req.tf) else config.SIGNAL_TIMEFRAME
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No candle data"}, status_code=503)
        from agents.volatility_derivative import analyse
        return analyse(
            df,
            smooth_period=req.smooth_period,
            use_ema=req.use_ema,
            peak_lookback=req.peak_lookback,
            avg_period=req.avg_period,
            trend_period=req.trend_period,
            tp_pct=req.tp_pct,
            sl_pct=req.sl_pct,
        )

    @app.get("/api/pine/token")
    async def pine_token(request: Request):
        """
        Hand the bundled terminal its credential.

        Only when the token is the ephemeral one *and* the caller is local, so
        the response can never travel off this machine. An operator who sets
        QT_PINE_API_TOKEN owns the secret and distributes it themselves; this
        endpoint refuses to leak it back to them.
        """
        if config.PINE_API_TOKEN:
            return JSONResponse(
                {"error": "This instance uses a configured QT_PINE_API_TOKEN; "
                          "send it as 'Authorization: Bearer <token>'."},
                status_code=403,
            )
        if not (config.BIND_IS_LOOPBACK and _is_loopback_peer(request)):
            return JSONResponse(
                {"error": "Ephemeral Pine tokens are issued to local callers "
                          "only. Set QT_PINE_API_TOKEN for remote access."},
                status_code=403,
            )
        return {"token": _EPHEMERAL_PINE_TOKEN}

    @app.post("/api/pine/execute")
    async def pine_execute(req: PineRequest, request: Request):
        if (refusal := _pine_auth_error(config, request)) is not None:
            return refusal
        tf = req.tf if _valid_tf(req.tf) else config.SIGNAL_TIMEFRAME
        df = store.get_candles(tf)
        if df.empty:
            return JSONResponse({"error": "No candle data"}, status_code=503)
        from agents.pine_executor import execute as pine_run
        return pine_run(req.code, df, timeout_s=config.PINE_TIMEOUT_SEC)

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
