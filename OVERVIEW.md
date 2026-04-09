# BTC Trading Terminal

A live Bitcoin algorithmic trading terminal that watches BTCUSDT on Binance, detects high-probability trade setups automatically, and paper trades them in real time.

---

## What This System Does

- Connects to Binance and streams live BTC price every second
- Loads ~1,000 bars of 15m candle history on startup
- Runs a volatility-based strategy to detect trade signals
- Paper trades every signal (no real money) and tracks full PnL history
- Shows everything on a live web terminal at `http://localhost:8080`

---

## The Strategy — Volatility Derivative v2

**File:** `agents/volatility_derivative.py`

Most strategies enter on price levels like support and resistance. This one enters on **volatility explosions** — moments when the market shifts from slow grinding to fast directional movement.

### 3 Conditions (all must be true at the same time)

| # | Condition | What It Means |
|---|---|---|
| 1 | Volatility just spiked above its recent peak | Market is suddenly moving much faster than normal — momentum is starting |
| 2 | Price moved UP this bar (BUY) or DOWN (SELL) | The spike has a clear direction, not just noise |
| 3 | Price is above EMA50 (BUY) or below EMA50 (SELL) | Trading with the bigger trend, not against it |

If all 3 fire → **enter trade**. If the spike goes against the trend → **ignore it, no trade**.

### Why Normalised Volatility?

A $100 move at $30,000 BTC is very different from a $100 move at $80,000.
Volatility is measured as **% move per bar** so it stays meaningful at any price level.

### Entry Timing

Signal fires on bar close → entry placed at **open of the next candle**.
This is realistic — it reflects how you would actually get filled in live trading.

### Take Profit & Stop Loss

| Level | Distance from Entry |
|---|---|
| Take Profit (TP) | +0.60% |
| Stop Loss (SL) | −0.25% |
| Risk : Reward | 1 : 2.4 |

### Backtest Result (1,000 candles, 15m)

| Metric | Value |
|---|---|
| Win Rate | 37% |
| Net PnL | Positive |
| Why profitable | Each winner pays 2.4× what a loss costs |

---

## Market Regimes

**File:** `agents/volatility_derivative.py`

Every bar is classified into one of three states:

| Regime | Condition | Action |
|---|---|---|
| **Expansion** | Volatility above recent peaks | Entries allowed |
| **Neutral** | Volatility between bands | Wait and watch |
| **Compression** | Volatility at recent lows, market coiling | No trades — watch only |

Compression zones are deliberately skipped. Low volatility breakouts have poor follow-through and generate false signals.

---

## Timeframe & Data

| File | Role |
|---|---|
| `data/binance_ws.py` | Live WebSocket price stream from Binance |
| `data/historical.py` | Loads candle history from Binance REST API on startup |
| `data/data_store.py` | In-memory store for candles and live price |

- **Signal timeframe:** 15m candles
- **Chart also shows:** 5m and 4H
- **Live price:** Binance WebSocket, updates every second
- **History on startup:** ~1,000 bars (~10 days of 15m data)

---

## Paper Trading Engine

**File:** `agents/paper_trader.py`

Simulates real trades without real money. Every entry, TP hit, SL hit, and PnL is recorded.

### Trade Lifecycle

```
Signal fires
  → Enter at LIVE market price (not historical bar price)
  → TP / SL checked every 10 seconds against live price
  → Price hits TP  →  WIN, close trade
  → Price hits SL  →  LOSS, close trade
  → Opposite signal fires  →  force close, flip direction
  → Manual close available anytime from the UI
```

### Stats Tracked

- Total trades, wins, losses
- Win rate %
- Total realised PnL
- Unrealised PnL on the currently open trade

---

## Pine Script Executor

**File:** `agents/pine_executor.py`

A custom Pine Script v5 / v6 interpreter written in Python.
Paste any standard TradingView strategy directly into the terminal — it runs against live candle data and plots the signals on the chart.

Supports:
- Ternary operators `? :`
- User-defined functions (single and multi-line)
- 30+ built-in TA indicators (`ta.rsi`, `ta.ema`, `ta.macd`, `ta.bb`, `ta.atr`, etc.)
- Arrays, type declarations, switch statements, for loops
- Full `strategy.entry` / `strategy.close` signal generation

---

## The Terminal UI

**File:** `static/terminal.html`
**URL:** `http://localhost:8080`

| Panel | What You See |
|---|---|
| Left — Chart | Live candlestick chart with EMA20, EMA50, VWAP, Volume, RSI subpanel |
| Right — VOL STRATEGY | Current signal, regime badge, TP/SL, open trade, full trade history |
| Right — PINE SCRIPT | Paste any Pine Script, run it, signals appear on the chart |

Switch between **5m / 15m / 4H** timeframes at the top.

---

## Entry Point & Live Loop

**File:** `main.py`

### On Startup
1. Load ~1,000 bars of 15m history from Binance
2. Replay all historical signals through the paper trader → trade history visible immediately on first load
3. Start the live Binance WebSocket stream

### Every 10 Seconds (Live Loop)
1. Check open trade TP/SL against live price
2. Re-run the strategy on latest candles
3. If new signal detected → enter at live market price
4. If signal still active but no open trade → re-enter (gap fill)

---

## File Map

```
main.py                        ← Start here. Entry point, startup, live loop.
config.py                      ← Candle limits, symbol, timeframe settings.

data/
  binance_ws.py                ← Live WebSocket price + candle stream.
  historical.py                ← Loads candle history from Binance REST API.
  data_store.py                ← In-memory store for candles and live price.

agents/
  volatility_derivative.py     ← THE strategy. All signal logic lives here.
  paper_trader.py              ← Trade execution, TP/SL monitoring, PnL tracking.
  pine_executor.py             ← Pine Script v5/v6 interpreter.

api/
  routes.py                    ← REST API and WebSocket endpoints.

static/
  terminal.html                ← The entire front-end UI (single file).
```

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Start the server
python main.py

# Open the terminal
http://localhost:8080
```

---

## Key Design Decisions

**Why paper trading?**
The system is built to validate the strategy in real market conditions before committing real capital. All signals are real — only the execution is simulated.

**Why next-bar-open entry?**
Entering at the signal bar's close is unrealistic — you can't fill at a price that just printed. Next-bar open is the earliest realistic entry and prevents look-ahead bias in backtesting.

**Why 1 : 2.4 risk-reward?**
At a 37% win rate you need at least 1 : 1.7 to break even. 1 : 2.4 gives a comfortable edge even if win rate drops slightly in live conditions.

**Why skip compression zones?**
During compression the market is coiling. Volatility expansions inside compression are often fakeouts. Waiting for a true expansion breakout filters out the majority of false signals.
