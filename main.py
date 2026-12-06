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
            use_atr = params.get("use_atr_stops", True)
            tp_mult = params.get("tp_atr_mult", 5.0)
            sl_mult = params.get("sl_atr_mult", 2.0)

            def _make_tp_sl(action: str, entry: float, atr_val: float = 0.0):
                if use_atr and atr_val > 0:
                    tp_d = atr_val * tp_mult
                    sl_d = atr_val * sl_mult
                else:
                    tp_d = entry * (tp_pct / 100.0)
                    sl_d = entry * (sl_pct / 100.0)
                if action == "BUY":
                    return (round(entry + tp_d, 2), round(max(0.01, entry - sl_d), 2))
                return (round(max(0.01, entry - tp_d), 2), round(entry + sl_d, 2))

            # New expansion crossover detected (gated by 4H HTF confluence + PaperTrader protections)
            if signals:
                from agents.confluence_layer import compute_htf_trend_series, compute_taker_ratio, evaluate_confluence
                s = signals[-1]
                if s["ts"] > paper_trader._last_sig_ts:
                    df4h = store.get_candles("4h")
                    htf_arr = compute_htf_trend_series(df4h, df.index, htf_seconds=14400)
                    tbr_arr = compute_taker_ratio(
                        df["volume"].values,
                        df["taker_buy_base"].values if "taker_buy_base" in df.columns else df["volume"].values * 0.0,
                    )
                    allowed, size_mult, conv_score = evaluate_confluence(
                        direction             = s["action"],
                        htf_trend             = int(htf_arr[-1]) if len(htf_arr) else 0,
                        taker_buy_ratio       = float(tbr_arr[-1]) if len(tbr_arr) else 0.5,
                        funding_rate          = store.get_funding_rate(),
                        use_htf_filter        = True,
                        use_conviction_sizing = True,
                    )
                    if allowed:
                        tp_live, sl_live = _make_tp_sl(s["action"], price, float(s.get("atr") or 0.0))
                        paper_trader.on_signal(
                            signal           = s["action"],
                            price            = price,
                            tp               = tp_live,
                            sl               = sl_live,
                            ts               = s["ts"],
                            conviction_score = conv_score,
                            size_mult        = size_mult,
                            signal_price     = float(s.get("price") or price),
                            source           = "LIVE",
                            enforce_guards   = True,
                        )
                    else:
                        paper_trader._last_sig_ts = s["ts"]
                        paper_trader._save_state()
                        logger.info(f"[paper] skipped {s['action']} signal (4H counter-trend)")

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

    # Resume persisted live state if present; otherwise replay historical signals once
    try:
        if paper_trader.has_persisted_state():
            price = float(df15["close"].iloc[-1])
            paper_trader.on_price(price, int(time.time()))
            stats = paper_trader.get_status(current_price=price)["stats"]
            logger.info(
                f"[paper] resumed persisted state → eq=${stats['equity']:,.2f}  "
                f"{stats['total']} trades ({stats['live_trades']} LIVE)  "
                f"{stats['wins']}W / {stats['losses']}L  rate={stats['success_rate']}%"
            )
        else:
            from agents.confluence_layer import compute_htf_trend_series, compute_taker_ratio, evaluate_confluence
            result  = analyse(df15)
            raw_signals = result.get("signals_history", [])
            df4h = store.get_candles("4h")
            htf_arr = compute_htf_trend_series(df4h, df15.index, htf_seconds=14400)
            tbr_arr = compute_taker_ratio(
                df15["volume"].values,
                df15["taker_buy_base"].values if "taker_buy_base" in df15.columns else df15["volume"].values * 0.0,
            )
            funding = store.get_funding_rate()
            signals = []
            for s in raw_signals:
                bidx = s.get("bar_idx", -1)
                htf_t = int(htf_arr[bidx]) if 0 <= bidx < len(htf_arr) else 0
                tbr_v = float(tbr_arr[bidx]) if 0 <= bidx < len(tbr_arr) else 0.5
                ok, sm, cs = evaluate_confluence(
                    direction=s["action"],
                    htf_trend=htf_t,
                    taker_buy_ratio=tbr_v,
                    funding_rate=funding,
                    use_htf_filter=True,
                    use_conviction_sizing=True,
                )
                if ok:
                    enriched = dict(s)
                    enriched["size_mult"] = sm
                    enriched["conviction_score"] = cs
                    signals.append(enriched)
            paper_trader.replay(signals, df15)
            price = float(df15["close"].iloc[-1])
            paper_trader.on_price(price, int(time.time()))
            stats = paper_trader.get_status(current_price=price)["stats"]
            logger.info(
                f"[paper] replayed {len(signals)} signals → eq=${stats['equity']:,.2f}  "
                f"{stats['total']} trades  {stats['wins']}W / {stats['losses']}L  "
                f"rate={stats['success_rate']}%"
            )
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
