<div align="center">

<img src="logo.png" alt="QuantTrader" width="280"/>

# QuantTrader

**Your desk. Your data. Zero exchange keys for the basics.**

*A live BTC/USDT terminal that streams real candles, runs a volatility-derivative brain, paper-trades with real TP/SL logic, and lets you throw Pine-style ideas at the same stack.*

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
| **Live pulse** | Aggregate trades + closed 5m/15m klines over WebSockets — not yesterday’s CSV cosplay |
| **Volatility derivative** | Bar-to-bar velocity → magnitude → smooth → adaptive bands → **BUY / SELL** with USD-style TP/SL (1 “pip” = **$1** on BTC) |
| **Paper that counts** | Startup **replay** across real OHLC bars, then live checks every ~10s — wins, losses, and stats before you touch the UI |
| **Pine, but yours** | A real subset of Pine-style syntax **transpiled to Python** — `ta.*`, entries, plots — against the same candles the app uses |
| **Terminal UI** | Dark, monospace, chart-forward — built to feel like a desk, not a marketing landing page |

---

## Under the hood (still accurate, less yawn)

Three lanes merge into one app:

1. **Ingest** — Historical **5m / 15m / 4h** from REST, then keep the tape hot with streams. Everything lands in a tight in-memory **data store**.
2. **Think** — The **volatility derivative** agent measures how fast price moves, smooths the chaos, and fires when smoothed vol crosses its own peak/low regime.
3. **Simulate** — **Paper trader** replays signal history on launch (so the dashboard isn’t empty), then rides live price for TP/SL and new crosses.

The browser terminal at **`/`** is FastAPI + static assets: charts, vol panel, Pine editor, PnL — all first-class citizens.

```mermaid
flowchart LR
  subgraph sources [Binance]
    REST[REST klines]
    WS[WebSocket streams]
  end
  subgraph core [QuantTrader]
    Store[(Data store)]
    Vol[Volatility derivative]
    Paper[Paper trader]
    Pine[Pine executor]
    API[FastAPI]
  end
  REST --> Store
  WS --> Store
  Store --> Vol
  Store --> Pine
  Vol --> Paper
  API --> Store
  API --> Vol
  API --> Pine
  API --> Paper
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
| `main.py` | Orchestration: history load → paper replay → WS + refresh tasks → uvicorn |
| `config.py` | Symbol, endpoints, candle windows |
| `data/historical.py` | Async OHLCV fetch + periodic refresh |
| `data/binance_ws.py` | WebSockets with reconnect backoff |
| `data/data_store.py` | Price + candle DataFrames, async-safe updates |
| `agents/volatility_derivative.py` | Signal math + series for the chart layer |
| `agents/paper_trader.py` | Opens, closes, replay, stats |
| `agents/pine_executor.py` | Pine → Python sandbox |
| `api/routes.py` | HTTP + WebSocket routes |
| `static/terminal.html` | The actual terminal experience |

---

## Hit the API

| Method | Path | What happens |
|--------|------|----------------|
| `GET` | `/` | Full terminal UI |
| `GET` | `/status` | OK, timestamp, price, candle counts |
| `GET` | `/api/candles/{tf}` | JSON OHLCV — `5m`, `15m`, `4h` |
| `GET` | `/api/paper/status` | Open position, recent trades, win rate, PnL |
| `POST` | `/api/volatility/analyse` | Run the vol strategy with custom params |
| `POST` | `/api/pine/execute` | Body: `{ "code": "...", "tf": "15m" }` |
| `WS` | `/ws/stream` | ~1 msg/s: `price` + `ts` |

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
