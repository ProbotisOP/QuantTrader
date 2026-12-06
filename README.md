<div align="center">

<img src="logo.png" alt="QuantTrader" width="280"/>

# QuantTrader

**Your desk. Your data. Zero exchange keys for the basics.**

*A live BTC/USDT terminal that streams real candles, runs a volatility-derivative v3 brain with 4H/order-flow/funding confluence, paper-trades persistently with backtest-parity sizing, lets you backtest & walk-forward optimize in milliseconds, and lets you throw Pine-style ideas at the same stack.*

<br/>

[![Python](https://img.shields.io/badge/python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Binance](https://img.shields.io/badge/data-Binance_F0B90B?style=for-the-badge&logo=bitcoin&logoColor=black)](https://www.binance.com/)

<br/>

[Quick start](#-fire-it-up) · [What’s inside](#-the-engine-room) · [API](#-hit-the-api) · [Layout](#-repo-map)

</div>

---

## Why this exists

Most “trading demos” are either a static chart or a black box. **QuantTrader** is the opposite: wires that are visible, signals you can tweak, and risk that stays **on paper** until *you* decide what happens next. Plug in, watch the WebSocket pulse, replay history on boot, and iterate on strategy without apologizing for being curious.

> **TL;DR** — Binance feeds the store. Volatility math suggests entries. Paper trader proves the loop. Pine executor is your playground. One `python main.py`, one browser tab.

---

## The vibe check

| You get | Why it hits |
|--------|-------------|
| **Live pulse** | Aggregate trades + closed 5m/15m klines (with taker buy volume) + live perp funding over Binance WS/REST |
| **Volatility derivative v3** | Normalised vol expansion + **ATR-adaptive TP/SL** (`5× / 2× ATR14`), EMA slope/alignment trend gate, and `2× ATR` anti-climax filter |
| **Confluence & protections** | Closed **4H/1D regime filter**, **taker flow + funding conviction sizing** (`0.70×–1.45×`), 4-bar post-loss cooldown, and `2%` daily loss kill-switch |
| **Persistent paper trader** | Disk-persisted (`paper_state.json` + `paper_trades.jsonl`) with 1× spot cap, gross paper vs. live-net (`0.04%` fee / `0.02%` slip) equity, and live fill slippage tracking |
| **O(N) Backtest & Walk-Forward** | Strictly causal zero-lookahead engine (~10ms / 1k bars), rolling OOS walk-forward optimizer, 3-method Monte Carlo, Sortino & Buy-and-Hold alpha metrics, and bar-by-bar replay UI |
| **Pine, but yours** | A real subset of Pine v5/v6 syntax **transpiled to Python** — `ta.*`, entries, plots — against the same candles the app uses |
| **Dual UI** | Dark monospace live terminal (`/`) + React/Lightweight-Charts backtest dashboard (`/backtest/`) |

---

## Under the hood (still accurate, less yawn)

Three lanes merge into one app:

1. **Ingest** — Historical **5m / 15m / 4h** OHLCV + `taker_buy_base` + Binance Futures funding rate from public REST, kept live via WebSockets in an in-memory **data store**.
2. **Think** — **Volatility Derivative v3** detects normalised vol breakouts with ATR-adaptive stops, EMA slope/alignment, and anti-climax filtering; the **Confluence Layer** gates by closed 4H trend and sizes by taker flow + funding conviction (`0.70×–1.45×`).
3. **Simulate & Validate** — **Paper trader** persists live trades to disk (surviving restarts with 1× risk-capped sizing, protections, and gross vs. live-net PnL); the **Backtest & Walk-Forward** engine validates everything OOS with Monte Carlo stress testing.

The live terminal is served at **`/`** and the React backtest/Monte-Carlo/replay dashboard at **`/backtest/`**.

```mermaid
flowchart LR
  subgraph sources [Binance Public APIs]
    REST[Spot REST klines]
    FAPI[Futures Funding]
    WS[WebSocket streams]
  end
  subgraph core [QuantTrader]
    Store[(Data store)]
    Vol["Vol Derivative v3"]
    Conf["Confluence & Protections"]
    Paper["Persistent Paper Trader"]
    BT["O(N) Backtester / WF / MC"]
    Pine["Pine Executor"]
    API[FastAPI]
  end
  REST --> Store
  FAPI --> Store
  WS --> Store
  Store --> Vol
  Store --> Conf
  Store --> Pine
  Vol --> Conf
  Conf --> Paper
  Vol --> BT
  Conf --> BT
  API --> Store
  API --> Vol
  API --> Pine
  API --> Paper
  API --> BT
```

---

## Fire it up

Python **3.10+** recommended.

```bash
cd btc_trading_system
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

**→** Open **[http://localhost:8080](http://localhost:8080)** and watch the header price tick.

No Binance API key needed for public market data. Drop a `.env` later if you extend config — `python-dotenv` is already in the stack.

### Docker

#### Run from Docker Hub (no build)

After the image is published, pull and run the container directly:

```bash
docker pull probotisop/quanttrader:latest
docker run -d --name quanttrader -p 8080:8080 probotisop/quanttrader:latest
```

Or with Compose:

```bash
docker compose -f docker-compose.prod.yml up -d
```

**→** Terminal at **[http://localhost:8080](http://localhost:8080)**, backtest UI at **[http://localhost:8080/backtest/](http://localhost:8080/backtest/)**.

#### Build locally

Builds the React backtest dashboard and runs the FastAPI server in one container.

```bash
docker compose up --build
```

Optional Telegram alerts: copy `.env.example` to `.env` and set `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`.

```bash
cp .env.example .env   # Windows: copy .env.example .env
docker compose up --build -d
```

#### Publish to Docker Hub

1. Create a [Docker Hub](https://hub.docker.com/) account and access token.
2. In this GitHub repo, add secrets:
   - `DOCKERHUB_USERNAME` — your Docker Hub username
   - `DOCKERHUB_TOKEN` — a Docker Hub access token (not your password)
3. Merge to `main` or run the **Publish Docker image** workflow manually from the Actions tab.

The workflow pushes `DOCKERHUB_USERNAME/quanttrader:latest` on every push to `main`, and versioned tags on git tags like `v1.0.0`.

---

## Repo map

| Path | What it’s doing |
|------|-----------------|
| `main.py` | Orchestration: history + funding load → persisted paper resume/replay → WS + live loop → uvicorn |
| `config.py` | Symbol, endpoints, candle windows |
| `data/historical.py` | Async Spot OHLCV + Futures funding fetch & periodic refresh |
| `data/binance_ws.py` | WebSockets (aggTrade + closed klines with taker buy volume) with reconnect backoff |
| `data/data_store.py` | Price, funding rate & candle DataFrames, async-safe updates |
| `agents/volatility_derivative.py` | Strictly causal O(N) Volatility Derivative v3 (ATR stops, trend quality, anti-climax) |
| `agents/confluence_layer.py` | Causal 4H/1D trend filter, taker flow ratio & perp funding conviction sizing |
| `agents/paper_trader.py` | Persistent backtest-parity paper engine (`paper_state.json` + `paper_trades.jsonl`) |
| `agents/monte_carlo_engine.py` | 3-method Monte Carlo (bootstrap, regime-switching, per-trade scaled fat-tail slippage) |
| `agents/pine_executor.py` | Pine v5/v6 → Python sandbox |
| `agents/telegram_notifier.py` | Trade entry/close alerts + matplotlib chart snapshots |
| `backtest/` | Event-driven O(N) backtester, rolling OOS walk-forward optimizer, metrics, TTL loader & WS replayer |
| `dashboard/` | React 19 + Lightweight Charts v5 backtest/walk-forward/Monte-Carlo/replay UI (builds to `static/backtest/`) |
| `api/routes.py` | Live terminal HTTP + WebSocket routes |
| `static/terminal.html` | Live trading terminal UI |
| `tests/test_backtest_suite.py` | Offline unit & invariant tests (causality, sizing, metrics, walk-forward, persistence) |

---

## Hit the API

| Method | Path | What happens |
|--------|------|----------------|
| `GET` | `/` | Live trading terminal UI |
| `GET` | `/backtest/` | Backtest, Walk-Forward, Monte Carlo & Replay dashboard |
| `GET` | `/status` | OK, timestamp, live price, perp funding rate, candle counts |
| `GET` | `/api/candles/{tf}` | JSON OHLCV — `5m`, `15m`, `4h` |
| `GET` | `/api/paper/status` | Open position, equity (gross & live-net est), live vs. replay stats, guard state |
| `GET` | `/api/paper/journal` | Persisted JSONL closed trade journal |
| `POST` | `/api/paper/close` | Force-close open paper position at live market price |
| `POST` | `/api/paper/reset` | Clear trade history and disk persistence |
| `POST` | `/api/volatility/analyse` | Run v3 strategy + live confluence snapshot with custom params |
| `POST` | `/api/backtest/run` | Run O(N) backtest with confluence & protections |
| `POST` | `/api/backtest/run_stream` | SSE-streamed backtest with real-time progress |
| `POST` | `/api/backtest/run_walkforward` | Rolling OOS walk-forward parameter optimization |
| `POST` | `/api/backtest/montecarlo` | 3-method Monte Carlo stress test on last backtest |
| `POST` | `/api/pine/execute` | Body: `{ "code": "...", "tf": "15m" }` |
| `WS` | `/ws/stream` | ~1 msg/s live `price` + `ts` |
| `WS` | `/ws/backtest/replay` | Bar-by-bar backtest replay stream |

### Run tests

```bash
python tests/test_backtest_suite.py
```

CORS is wide open for local dev — **lock it down** before you ship anything public.

---

## Stack (the receipts)

`fastapi` · `uvicorn` · `pandas` · `numpy` · `aiohttp` · `websockets` · `python-dotenv` · `plotly` · `kaleido`

---

## Disclaimer

**Not a broker. Not financial advice.** Crypto moves fast; paper PnL is not a promise of live results. Laws vary by region — you own your choices.

---

<div align="center">

**QuantTrader** — *chart it, signal it, break it, rebuild it.*

</div>
