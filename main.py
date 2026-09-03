"""
QuantTrader — entry point.

Startup order:
  1. load configuration and validate it
  2. load historical candles for every configured timeframe
  3. replay historical signals through the paper trader so the dashboard is not
     empty on first load
  4. start the WebSocket streams, the REST refresh loop, and the trading loop
  5. serve the API

Everything that used to be hard-coded here — the 15m signal timeframe, the
strategy, the bind address, the loop interval — now comes from ``config``, so
switching to 4h is an environment variable rather than an edit.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
import time
from typing import Optional

# Load .env before anything reads os.getenv().
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

sys.path.insert(0, os.path.dirname(__file__))

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import config
from data.data_store import store
from data.historical import load_all_historical, refresh_candles_loop
from data.binance_ws import start_all_streams
from api.routes import attach_routes
from backtest.api.routes import attach_backtest_routes
from backtest.strategy import build_strategy

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

_tasks: list[asyncio.Task] = []


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup and shutdown in one place.

    Replaces ``@app.on_event("startup")``, which is deprecated, and gives the
    background tasks somewhere to be cancelled — previously they were created
    with no handle and could not be shut down cleanly.
    """
    await _startup()
    try:
        yield
    finally:
        await _shutdown()


app = FastAPI(title="QuantTrader", lifespan=lifespan)
# Not allow_origins=["*"]: the terminal is same-origin with the API and needs no
# CORS at all, while a wildcard lets any page the operator visits read every
# response from this port — including the Pine execution token. Configure
# QT_CORS_ORIGINS only for a separate front-end during development.
if config.CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=list(config.CORS_ORIGINS),
                       allow_methods=["*"], allow_headers=["*"])

attach_routes(app, store)
attach_backtest_routes(app, store)


def _configure_paper_trader():
    """Point the paper trader at the same costs and limits the backtester uses."""
    from agents.paper_trader import PaperTrader
    import agents.paper_trader as pt_mod

    pt_mod.paper_trader = PaperTrader(
        initial_capital=config.INITIAL_CAPITAL,
        risk_per_trade_pct=config.RISK_PER_TRADE_PCT,
        max_leverage=config.MAX_LEVERAGE,
        fee_pct=config.FEE_PCT,
        slippage_pct=config.SLIPPAGE_PCT,
        journal=config.JOURNAL_TRADES,
    )
    return pt_mod.paper_trader


async def _startup() -> None:
    from agents.telegram_notifier import discover_chat_id, notify_startup

    logger.info("=" * 60)
    logger.info("  QuantTrader starting")
    logger.info("  %s", config.describe())
    logger.info("=" * 60)

    if not config.PAPER_TRADING:
        logger.warning(
            "PAPER_TRADING is disabled in config, but this build has no live "
            "order routing. Nothing will be sent to an exchange."
        )

    paper_trader = _configure_paper_trader()
    strategy = build_strategy(config.STRATEGY)
    logger.info("strategy: %s v%s  params=%s",
                strategy.name, strategy.version, strategy.params())

    chat_id = await discover_chat_id()
    if chat_id:
        logger.info("[telegram] ready — chat_id %s", chat_id)
    else:
        logger.info("[telegram] disabled (no token or no chat_id)")

    logger.info("loading historical candles...")
    try:
        await load_all_historical(store)
    except Exception:
        logger.exception("historical load failed; starting with an empty store")

    tf = config.SIGNAL_TIMEFRAME
    df = store.get_candles(tf)
    if df.empty:
        logger.warning("no %s candles available; skipping startup replay", tf)
    else:
        logger.info("  %s candles: %d  last close %.2f",
                    tf, len(df), float(df["close"].iloc[-1]))
        try:
            _replay_history(paper_trader, strategy, df)
            stats = paper_trader.get_status()["stats"]
            logger.info("[paper] replay -> %d trades  %dW/%dL  win=%s%%  pnl=%s",
                        stats["total"], stats["wins"], stats["losses"],
                        stats["success_rate"], stats["total_pnl"])
            if chat_id:
                await notify_startup(stats)
        except Exception:
            logger.exception("[paper] startup replay failed")

    _tasks.append(asyncio.create_task(start_all_streams(), name="ws-streams"))
    _tasks.append(asyncio.create_task(
        refresh_candles_loop(store, config.REFRESH_INTERVAL_SEC), name="refresh"))
    _tasks.append(asyncio.create_task(_trading_loop(strategy), name="trading"))

    logger.info("  listening on http://%s:%d", config.BIND_HOST, config.BIND_PORT)
    logger.info("=" * 60)


async def _shutdown() -> None:
    logger.info("shutting down %d background task(s)", len(_tasks))
    for t in _tasks:
        t.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()
    logger.info("shutdown complete")


def _replay_history(paper_trader, strategy, df) -> None:
    """
    Replay historical signals so the dashboard opens with real history.

    ``last_bar_closed=False``: the newest row from REST is the bar still forming,
    and replaying it would enter a trade on evidence that can still change.
    """
    signals = strategy.generate(df, last_bar_closed=False)
    if not signals:
        return
    ts_to_open = {int(t.timestamp()): float(o)
                  for t, o in zip(df.index, df["open"].to_numpy())}
    step = config.seconds(config.SIGNAL_TIMEFRAME)
    strategy_id = f"{strategy.name}/v{strategy.version}"

    replay_rows = []
    for s in signals:
        entry_ts = s.signal_ts + step          # fill at the next bar's open
        price = ts_to_open.get(entry_ts)
        if price is None:
            continue                            # no next bar yet
        # Percentages, not absolute levels: the paper trader anchors them to the
        # realised fill so the configured risk:reward survives slippage.
        replay_rows.append({"ts": entry_ts, "signal_ts": s.signal_ts,
                            "action": s.action, "price": price,
                            "tp_pct": s.tp_pct or config.TP_PCT,
                            "sl_pct": s.sl_pct or config.SL_PCT,
                            "regime": s.regime, "strategy": strategy_id})
    paper_trader.replay(replay_rows, df)


def _levels(action: str, price: float, tp_pct: float, sl_pct: float) -> tuple[float, float]:
    """
    TP/SL as absolute prices from a reference price. Display helper only.

    The trading path does NOT use this. It hands percentages to the paper
    trader, which anchors them to the realised fill. Anchoring to the
    pre-slippage signal price instead drifts the true risk:reward by about the
    slippage fraction — measured on a live 4h trade as R:R 0.740 against an
    intended 0.749, a -1.2% error, and inconsistent with what
    ``PositionManager.open_position`` does in the backtester.
    """
    if action == "BUY":
        return (round(price * (1 + tp_pct / 100), 2),
                round(price * (1 - sl_pct / 100), 2))
    return (round(price * (1 - tp_pct / 100), 2),
            round(price * (1 + sl_pct / 100), 2))


async def _trading_loop(strategy) -> None:
    """
    Resolve open positions against the live price, then act on confirmed signals.

    Guards, each one a bug that used to exist here:

    * a stale price feed halts trading. ``last_update_ts`` was recorded and never
      checked, so a dead feed served a frozen price indefinitely and the loop
      kept trading on it.
    * signals come from ``last_bar_closed=False``, so the forming bar can never
      confirm one.
    * de-duplication keys on the signal bar. The removed gap-fill branch stamped
      signals with ``time.time()``, and because candle timestamps are always in
      the past that watermark permanently blocked every later real signal.
    * one signal bar opens at most one trade. The same branch used to re-enter
      every loop tick for as long as a regime persisted.
    * a signal is not a trade. Every entry passes :class:`quant.gate.LiveGate`
      first, which labels the strategy's own history over this frame and refuses
      the fill unless the lower bound of its measured hit rate clears the
      breakeven implied by the geometry and the fee schedule. The loop used to
      hang ``config.TP_PCT``/``SL_PCT`` on the fill and send it, which is how a
      0.75:1 bracket with an unmeasured hit rate reached the exchange.
    """
    from agents.paper_trader import paper_trader as _pt
    from agents.telegram_notifier import notify_signal, notify_close
    from quant.costs import CostModel
    from quant.gate import Geometry, LiveGate
    from quant.plan import RiskLimits

    import agents.paper_trader as pt_mod

    tf = config.SIGNAL_TIMEFRAME
    interval = config.LOOP_INTERVAL_SEC
    gate = LiveGate(
        geometry=Geometry(mode=config.BARRIER_MODE, sl_sigma=config.SL_SIGMA,
                          rr=config.TARGET_RR, sl_pct=config.SL_PCT,
                          tp_pct=config.TP_PCT,
                          sigma_length=config.SIGMA_LENGTH,
                          max_bars=config.MAX_HOLDING_BARS),
        cost=CostModel(fee_pct=config.FEE_PCT, slippage_pct=config.SLIPPAGE_PCT),
        limits=RiskLimits(risk_pct=config.RISK_PER_TRADE_PCT,
                          max_leverage=config.MAX_LEVERAGE),
        timeframe=tf, n_trials=config.EDGE_TRIALS,
        require_edge=config.REQUIRE_POSITIVE_EV,
    )
    if config.REQUIRE_POSITIVE_EV:
        logger.info("[gate] armed: %s, and a signal is only filled if its "
                    "measured hit-rate lower bound clears breakeven",
                    gate.geometry.describe())
    else:
        logger.warning("[gate] DISABLED (QT_REQUIRE_POSITIVE_EV=0): every signal "
                       "will be filled and expectancy is asserted, not measured")

    # Start the watermark at whatever the startup replay already produced.
    # Initialising this to 0 meant the first tick treated every replayed
    # historical trade as newly closed and fired an alert for each one — 36
    # notifications in a row on boot.
    prev_closed = pt_mod.paper_trader._stats["total"]
    prev_open_uid: Optional[str] = (
        pt_mod.paper_trader.open_trade.uid if pt_mod.paper_trader.open_trade else None
    )
    warned_stale = False
    vetoed_ts = 0
    logger.info("[trading] loop started on %s, %d replayed trade(s) will not be alerted",
                tf, prev_closed)

    while True:
        await asyncio.sleep(interval)
        try:
            paper_trader = pt_mod.paper_trader
            price = store.get_price()

            if store.is_stale():
                if not warned_stale:
                    logger.warning(
                        "[trading] price feed stale (%s s old) — holding, no new entries",
                        store.price_age_sec() and round(store.price_age_sec(), 1),
                    )
                    warned_stale = True
                continue
            warned_stale = False

            if price <= 0:
                continue
            now = int(time.time())

            paper_trader.on_price(price, now)

            df = store.get_candles(tf)
            if df.empty:
                continue

            signals = strategy.generate(df, last_bar_closed=False)
            if signals:
                s = signals[-1]
                if s.signal_ts > paper_trader._last_sig_ts:
                    # Every signal is priced and scored before it is filled. The
                    # loop used to open a position here unconditionally; the gate
                    # is what makes the difference between a measured trade and
                    # a hopeful one, so a SKIP is logged with its arithmetic and
                    # the bar is remembered so the veto is not re-logged on
                    # every tick until the next bar closes.
                    decision = gate.evaluate(
                        s.action, price, df, signals,
                        equity=paper_trader.equity)
                    if not decision.take:
                        if s.signal_ts != vetoed_ts:
                            vetoed_ts = s.signal_ts
                            for line in decision.lines():
                                logger.info("[gate] %s", line)
                        continue
                    plan = decision.plan
                    # Percentages, not absolute levels: the paper trader anchors
                    # them to the realised fill, matching the backtest engine.
                    opened = paper_trader.on_signal(
                        signal=s.action, price=price,
                        tp_pct=plan.tp_pct, sl_pct=plan.sl_pct,
                        ts=now, signal_ts=s.signal_ts, regime=s.regime,
                        strategy=f"{strategy.name}/v{strategy.version}",
                    )
                    if opened:
                        logger.info(
                            "[trading] %s %s @ %.2f  (signal bar %s, regime=%s, "
                            "%.2f%% stop at %.2f:1, expectancy %+.4fR)",
                            s.action, tf, price, s.signal_ts, s.regime,
                            plan.sl_pct, plan.rr, plan.expectancy_r,
                        )

            prev_closed, prev_open_uid = await _notify_changes(
                paper_trader, df, prev_closed, prev_open_uid,
                notify_signal, notify_close,
            )

        except asyncio.CancelledError:
            logger.info("[trading] loop cancelled")
            raise
        except Exception:
            logger.exception("[trading] loop error; continuing")


async def _notify_changes(trader, df, prev_closed, prev_open_uid,
                          notify_signal, notify_close):
    """
    Telegram alerts for newly closed and newly opened trades.

    ``MAX_CLOSE_ALERTS_PER_TICK`` caps a burst. If several trades close between
    ticks the newest few are sent individually and the rest are counted, rather
    than firing one API call per trade and tripping Telegram's per-chat rate
    limit.
    """
    MAX_CLOSE_ALERTS_PER_TICK = 3

    cur_closed = trader._stats["total"]
    if cur_closed > prev_closed:
        new_count = cur_closed - prev_closed
        stats = trader.get_status()["stats"]
        recent = trader.closed_trades[-min(new_count, MAX_CLOSE_ALERTS_PER_TICK):]
        if new_count > len(recent):
            logger.info("[telegram] %d trades closed this tick; alerting the newest %d",
                        new_count, len(recent))
        for trade in recent:
            try:
                await notify_close(trade.to_dict(), stats, df=df)
            except Exception as exc:
                logger.error("[telegram] notify_close failed: %s", exc)
        prev_closed = cur_closed

    cur = trader.open_trade
    cur_uid = cur.uid if cur else None
    if cur_uid and cur_uid != prev_open_uid:
        stats = trader.get_status()["stats"]
        try:
            await notify_signal(cur.to_dict(), stats, df=df)
        except Exception as exc:
            logger.error("[telegram] notify_signal failed: %s", exc)
    return prev_closed, cur_uid


if __name__ == "__main__":
    uvicorn.run("main:app", host=config.BIND_HOST, port=config.BIND_PORT,
                reload=False, log_level=config.LOG_LEVEL.lower())
