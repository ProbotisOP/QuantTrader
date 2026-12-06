"""
Backtest Configuration
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BacktestConfig:
    # Capital
    initial_capital: float = 10_000.0   # starting USDT balance

    # Trade sizing  (risk-based: risk_per_trade % of capital per trade, capped by max_leverage)
    risk_per_trade_pct: float = 1.0      # % of capital to risk per trade
    max_leverage:       float = 1.0      # max notional / equity cap (1.0 = spot, no leverage)

    # Fees & slippage (0 = pure paper trading, matches the live paper_trader exactly)
    # Set fee_pct=0.04 and slippage_pct=0.02 for realistic live-trading simulation
    fee_pct:      float = 0.0
    slippage_pct: float = 0.0
    force_refresh: bool = False

    # Strategy parameters (passed to volatility_derivative.analyse)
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

    # Confluence & Protections (QuantLeak-inspired layers)
    use_htf_filter:        bool  = True    # gate entries by closed higher-TF EMA50 trend
    use_conviction_sizing: bool  = True    # scale risk 0.70x-1.45x by taker flow + HTF + funding
    use_funding_guard:     bool  = False   # optional hard veto on extreme crowded funding (>0.03%)
    cooldown_bars:         int   = 4       # post-loss cooldown bars (0 = disabled)
    max_daily_loss_pct:    float = 2.0     # daily drawdown kill-switch % (0 = disabled)

    # Walk-forward
    walk_forward:     bool  = False
    train_bars:       int   = 700
    test_bars:        int   = 300
    step_bars:        int   = 150     # how many bars to slide each window

    # Data
    symbol:    str = "BTCUSDT"
    timeframe: str = "15m"

    # Replay speed (bars per second during live replay)
    replay_speed: float = 10.0


@dataclass
class BacktestResult:
    config:         BacktestConfig
    trades:         list[dict]    = field(default_factory=list)
    equity_curve:   list[dict]    = field(default_factory=list)   # [{ts, equity}]
    metrics:        dict          = field(default_factory=dict)
    candles:        list[dict]    = field(default_factory=list)   # raw OHLCV for charting
    signals:        list[dict]    = field(default_factory=list)   # signal markers
    walk_forward_windows: list[dict] = field(default_factory=list)
