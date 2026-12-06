export interface OHLCBar {
  t: number; o: number; h: number; l: number; c: number; v: number;
}

export interface EquityPoint { ts: number; equity: number; }

export interface Trade {
  id: number;
  direction: 'BUY' | 'SELL';
  entry: number;
  tp: number;
  sl: number;
  qty: number;
  notional?: number;
  open_ts: number;
  close_ts: number | null;
  close_price: number | null;
  pnl: number | null;
  pnl_pct: number | null;
  status: 'OPEN' | 'WIN' | 'LOSS';
  close_reason: string;
  entry_fee: number;
  exit_fee: number;
  regime?: string;
  conviction_score?: number;
  size_mult?: number;
}

export interface Signal {
  ts: number;
  action: 'BUY' | 'SELL';
  price: number;
  regime: string;
}

export interface Metrics {
  total_trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  total_pnl: number;
  gross_profit: number;
  gross_loss: number;
  profit_factor: number | null;
  avg_win: number;
  avg_loss: number;
  expectancy: number;
  total_fees: number;
  sharpe: number;
  sortino?: number;
  max_drawdown_pct: number;
  max_drawdown_abs: number;
  cagr_pct: number | null;
  calmar: number | null;
  best_trade: number;
  worst_trade: number;
  max_consec_wins: number;
  max_consec_losses: number;
  initial_capital: number;
  final_equity: number;
  return_pct: number;
  benchmark_return_pct?: number | null;
  alpha_vs_bh_pct?: number | null;
  protections_blocked?: number;
}

export interface BacktestConfig {
  symbol: string;
  timeframe: string;
  initial_capital: number;
  risk_per_trade_pct?: number;
  max_leverage?: number;
  fee_pct?: number;
  slippage_pct?: number;
  tp_pct: number;
  sl_pct: number;
  use_atr_stops?: boolean;
  atr_period?: number;
  tp_atr_mult?: number;
  sl_atr_mult?: number;
  use_trend_confirm?: boolean;
  max_climax_atr?: number;
  use_htf_filter?: boolean;
  use_conviction_sizing?: boolean;
  use_funding_guard?: boolean;
  cooldown_bars?: number;
  max_daily_loss_pct?: number;
  walk_forward: boolean;
}

export interface BacktestResult {
  metrics: Metrics;
  trades: Trade[];
  equity_curve: EquityPoint[];
  candles: OHLCBar[];
  signals: Signal[];
  walk_forward_windows: Record<string, unknown>[];
  config: BacktestConfig;
}

export interface RunRequest {
  data_source: 'binance' | 'csv' | 'store';
  csv_url: string;
  symbol: string;
  timeframe: string;
  limit: number;
  initial_capital: number;
  risk_per_trade_pct: number;
  max_leverage: number;
  fee_pct: number;
  slippage_pct: number;
  force_refresh: boolean;
  smooth_period: number;
  use_ema: boolean;
  peak_lookback: number;
  avg_period: number;
  trend_period: number;
  tp_pct: number;
  sl_pct: number;
  use_atr_stops: boolean;
  atr_period: number;
  tp_atr_mult: number;
  sl_atr_mult: number;
  use_trend_confirm: boolean;
  max_climax_atr: number;
  use_htf_filter: boolean;
  use_conviction_sizing: boolean;
  use_funding_guard: boolean;
  cooldown_bars: number;
  max_daily_loss_pct: number;
  walk_forward: boolean;
  train_bars: number;
  test_bars: number;
  step_bars: number;
  replay_speed: number;
}

export type ReplayState = 'idle' | 'running' | 'paused' | 'done';

export interface ReplayBar {
  type: 'bar' | 'done' | 'ping';
  bar_index: number;
  total_bars: number;
  candle: OHLCBar;
  equity: EquityPoint;
  signal: Signal | null;
  trades: Trade[];
  state: ReplayState;
}
