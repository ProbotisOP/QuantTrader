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

    # Trade sizing  (risk-based: risk_per_trade % of capital per trade)
    risk_per_trade_pct: float = 1.0      # % of capital to risk per trade
    # Hard cap on entry notional as a multiple of equity. Risk-based sizing with
    # a 0.25% stop implies ~4x leverage at 1% risk; without a cap that is silent.
    max_leverage:       float = 1.0

    # Fees & slippage. Defaults model a real taker round-trip on Binance spot.
    # Set both to 0.0 only to reproduce the old cost-free numbers for comparison.
    fee_pct:      float = 0.04
    slippage_pct: float = 0.02

    # Strategy parameters (passed to volatility_derivative.analyse)
    smooth_period: int   = 10
    use_ema:       bool  = True
    peak_lookback: int   = 14
    avg_period:    int   = 7
    trend_period:  int   = 50
    tp_pct:        float = 0.60
    sl_pct:        float = 0.25
    # Research switch: trade the opposite of every signal. If a strategy is
    # merely useless its inverse is also useless (zero edge flipped is still
    # zero); if the inverse is reliably profitable the entry is anti-predictive
    # and worth keeping upside-down. Costs are paid either way, so this is not
    # a sign flip of the result.
    invert_signals: bool = False

    # Strategy selection. None keeps the legacy volatility_derivative path so
    # existing callers behave identically.
    strategy_name:   Optional[str] = None
    strategy_params: dict = field(default_factory=dict)

    # Time-based exit. Mean-reversion entries expect to be right within a few
    # bars; without a clock they sit in a losing position until the stop, which
    # both hides the failure and inflates exposure. 0 disables.
    max_holding_bars: int = 0

    # Walk-forward
    walk_forward:     bool  = False
    train_bars:       int   = 700
    test_bars:        int   = 300
    # Bars to advance each window. Must be >= test_bars, otherwise test windows
    # overlap and the same trade is counted in more than one window.
    step_bars:        int   = 300
    # Bars of history fed to the strategy before a window's first tradable bar,
    # so indicators are warm and window results are comparable to a full run.
    warmup_bars:      int   = 150

    # Minimum sample size before a result is treated as meaningful at all.
    min_trades_for_significance: int = 30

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
