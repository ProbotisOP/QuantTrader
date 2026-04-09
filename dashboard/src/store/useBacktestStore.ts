import { create } from 'zustand';
import type { BacktestResult, RunRequest, ReplayState, OHLCBar, EquityPoint, Trade, Signal } from '../types';

export interface ProgressState {
  pct:   number;
  stage: string;
  msg:   string;
  bar?:  number;
  total?: number;
}

interface BacktestStore {
  // Form state
  request: RunRequest;
  setRequest: (partial: Partial<RunRequest>) => void;

  // Result
  result: BacktestResult | null;
  loading: boolean;
  progress: ProgressState | null;
  error: string | null;
  setResult: (r: BacktestResult) => void;
  setLoading: (v: boolean) => void;
  setProgress: (p: ProgressState | null) => void;
  setError: (e: string | null) => void;

  // Replay
  replayState: ReplayState;
  replayBar: number;
  replayTotal: number;
  replayCandles: OHLCBar[];
  replayEquity: EquityPoint[];
  replayTrades: Trade[];
  replaySignals: Signal[];
  setReplayState: (s: ReplayState) => void;
  appendReplayBar: (candle: OHLCBar, equity: EquityPoint, signal: Signal | null, trades: Trade[], bar: number, total: number) => void;
  resetReplay: () => void;
}

const DEFAULT_REQUEST: RunRequest = {
  data_source:        'binance',
  csv_url:            '',
  symbol:             'BTCUSDT',
  timeframe:          '15m',
  limit:              1000,
  initial_capital:    10000,
  risk_per_trade_pct: 1.0,
  fee_pct:            0.0,    // paper trading: no fees
  slippage_pct:       0.0,    // paper trading: no slippage
  smooth_period:      10,
  use_ema:            true,
  peak_lookback:      14,
  avg_period:         7,
  trend_period:       50,
  tp_pct:             0.60,
  sl_pct:             0.25,
  walk_forward:       false,
  train_bars:         700,
  test_bars:          300,
  step_bars:          150,
  replay_speed:       10,
};

export const useBacktestStore = create<BacktestStore>((set) => ({
  request:    DEFAULT_REQUEST,
  setRequest: (partial) => set((s) => ({ request: { ...s.request, ...partial } })),

  result:    null,
  loading:   false,
  progress:  null,
  error:     null,
  setResult:   (r) => set({ result: r, error: null, loading: false, progress: null }),
  setLoading:  (v) => set({ loading: v, progress: v ? { pct: 0, stage: 'start', msg: 'Starting…' } : null }),
  setProgress: (p) => set({ progress: p }),
  setError:    (e) => set({ error: e, loading: false, progress: null }),

  replayState:   'idle',
  replayBar:     0,
  replayTotal:   0,
  replayCandles: [],
  replayEquity:  [],
  replayTrades:  [],
  replaySignals: [],

  setReplayState: (s) => set({ replayState: s }),
  appendReplayBar: (candle, equity, signal, trades, bar, total) =>
    set((st) => ({
      replayCandles: [...st.replayCandles, candle],
      replayEquity:  [...st.replayEquity,  equity],
      replaySignals: signal ? [...st.replaySignals, signal] : st.replaySignals,
      replayTrades:  trades.length ? [...st.replayTrades, ...trades] : st.replayTrades,
      replayBar:     bar,
      replayTotal:   total,
    })),
  resetReplay: () =>
    set({ replayCandles: [], replayEquity: [], replayTrades: [], replaySignals: [], replayBar: 0, replayTotal: 0, replayState: 'idle' }),
}));
