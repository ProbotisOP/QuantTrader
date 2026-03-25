from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # Binance endpoints
    BINANCE_WS_BASE: str = "wss://stream.binance.com:9443/ws"
    BINANCE_REST_BASE: str = "https://api.binance.com/api/v3"

    # Trading pair
    SYMBOL: str = "BTCUSDT"
    SYMBOL_LOWER: str = "btcusdt"

    # Timeframes
    TF_ENTRY: str = "5m"       # entry optimization
    TF_EXECUTION: str = "15m"  # signal execution
    TF_TREND: str = "4h"       # trend bias

    # Historical candles to fetch
    CANDLES_5M: int = 200
    CANDLES_15M: int = 200
    CANDLES_4H: int = 100

    # Whale detection threshold (USD)
    WHALE_THRESHOLD_USD: float = 500_000.0

    # Risk parameters
    PORTFOLIO_SIZE_USD: float = float(os.getenv("PORTFOLIO_SIZE", "10000"))
    RISK_PCT: float = float(os.getenv("RISK_PCT", "0.01"))  # 1% per trade

    # News API (CryptoCompare - free tier)
    CRYPTOCOMPARE_API_KEY: str = os.getenv("CRYPTOCOMPARE_API_KEY", "")
    NEWS_FETCH_INTERVAL_SEC: int = 300  # 5 minutes

    # ── Adaptive confidence engine ────────────────────────────────────────
    # Fixed floor/ceiling; dynamic engine adjusts within this band
    ADAPTIVE_THRESHOLD_MIN: float = 0.50
    ADAPTIVE_THRESHOLD_MAX: float = 0.85
    ADAPTIVE_THRESHOLD_BASE: float = 0.65

    # Legacy — used only as fallback if adaptive engine has no data
    MIN_TRADE_CONFIDENCE: float = 0.65
    MIN_CONFLUENCE_SCORE: float = 0.55

    # ── Setup lifecycle ───────────────────────────────────────────────────
    SETUP_MAX_AGE_SEC: int = 4 * 3600     # invalidate after 4 hours
    SETUP_FORMING_SCORE: float = 0.40     # below this → ignored
    SETUP_CONFIRMING_RATIO: float = 0.85  # threshold * 0.85 → confirming

    # ── Pattern detection ─────────────────────────────────────────────────
    CONSOLIDATION_RANGE_PCT: float = 0.015
    BREAKOUT_VOLUME_MULTIPLIER: float = 1.8

    # ── Structure ─────────────────────────────────────────────────────────
    PIVOT_LOOKBACK: int = 5
    BOS_CONFIRMATION_CANDLES: int = 2

    # ── Whale / delta intelligence ────────────────────────────────────────
    # Order book history depth for spoofing detection
    OB_HISTORY_DEPTH: int = 30            # snapshots retained
    OB_SPOOF_THRESHOLD_BTC: float = 5.0   # orders ≥ 5 BTC watched
    OB_SPOOF_DISAPPEAR_SEC: float = 8.0   # gone in <8s without fill = suspect
    DELTA_WINDOW_SEC: int = 300           # 5-min rolling CVD window
    ABSORPTION_LOOKBACK: int = 20         # candles to check for absorption

    # ── Entry optimizer ───────────────────────────────────────────────────
    RETEST_PROXIMITY_PCT: float = 0.003   # within 0.3% of breakout level
    PULLBACK_RSI_ZONE: tuple = (42, 58)   # RSI pullback zone for entries

    # ── Trade quality scoring ─────────────────────────────────────────────
    QUALITY_MIN_GRADE: float = 0.60       # below this → reject regardless of confluence
    MIN_RR_RATIO: float = 1.5

    # Visualization output
    CHART_OUTPUT_DIR: str = "/Users/satnams/Documents/btc_trading_system/charts"


config = Config()
