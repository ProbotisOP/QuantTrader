import { useState } from 'react';
import { useBacktestStore } from './store/useBacktestStore';
import { Controls }        from './components/Controls';
import { MetricsSummary }  from './components/MetricsSummary';
import { CandleChart }     from './components/CandleChart';
import { EquityCurve }     from './components/EquityCurve';
import { DrawdownChart }   from './components/DrawdownChart';
import { TradeLog }        from './components/TradeLog';
import { ReplayControls }  from './components/ReplayControls';
import { ProgressLoader }  from './components/ProgressLoader';
import { MonteCarloPanel } from './components/MonteCarloPanel';

type ResultTab = 'overview' | 'candles' | 'trades' | 'replay' | 'montecarlo';

export default function App() {
  const { result, loading, progress, error, replayCandles, replayEquity, replayTrades, replaySignals, replayState } = useBacktestStore();
  const [tab, setTab] = useState<ResultTab>('overview');

  const showReplayData = replayState !== 'idle' && replayCandles.length > 0;
  const displayCandles = showReplayData && tab === 'replay' ? replayCandles : result?.candles ?? [];
  const displayEquity  = showReplayData && tab === 'replay' ? replayEquity  : result?.equity_curve ?? [];
  const displayTrades  = showReplayData && tab === 'replay' ? replayTrades  : result?.trades ?? [];
  const displaySignals = showReplayData && tab === 'replay' ? replaySignals : result?.signals ?? [];

  const TabBtn = ({ id, label }: { id: ResultTab; label: string }) => (
    <button
      onClick={() => setTab(id)}
      style={{
        background: tab === id ? '#1f6feb' : '#21262d',
        border: '1px solid ' + (tab === id ? '#388bfd' : '#30363d'),
        color: '#e6edf3', borderRadius: 6, padding: '5px 14px',
        cursor: 'pointer', fontSize: 12, fontWeight: 600,
      }}
    >
      {label}
    </button>
  );

  return (
    <div style={{ background: '#0d1117', minHeight: '100vh', color: '#e6edf3', fontFamily: 'system-ui, monospace', padding: 16 }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 16 }}>
        <span style={{ fontSize: 20, fontWeight: 700, color: '#58a6ff' }}>BTC Backtester</span>
        <span style={{ color: '#7d8590', fontSize: 12 }}>Volatility Derivative v2 · Event-Driven</span>
        <span style={{ marginLeft: 'auto' }}>
          <a href="/" style={{ color: '#58a6ff', fontSize: 12, textDecoration: 'none' }}>← Live Terminal</a>
        </span>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '280px 1fr', gap: 16, alignItems: 'start' }}>
        {/* Left sidebar */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <Controls />
          {result && <ReplayControls />}
        </div>

        {/* Main content */}
        <div>
          {error && (
            <div style={{ background: '#300', border: '1px solid #f85149', borderRadius: 6, padding: 12, color: '#f85149', marginBottom: 12, fontSize: 13 }}>
              Error: {error}
            </div>
          )}

          {loading && progress && (
            <ProgressLoader progress={progress} />
          )}

          {!loading && !result && (
            <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 40, textAlign: 'center', color: '#7d8590' }}>
              <div style={{ fontSize: 32, marginBottom: 8 }}>📊</div>
              <div style={{ fontSize: 14 }}>Configure settings on the left and click <b style={{ color: '#e6edf3' }}>Run Backtest</b></div>
            </div>
          )}

          {!loading && result && (
            <div>
              {/* Tabs */}
              <div style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
                <TabBtn id="overview" label="Overview" />
                <TabBtn id="candles"  label="Chart" />
                <TabBtn id="trades"   label={`Trades (${result.trades.length})`} />
                <TabBtn id="replay"      label="Replay" />
                <TabBtn id="montecarlo" label="🎲 Monte Carlo" />
              </div>

              {tab === 'overview' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                    <MetricsSummary metrics={result.metrics} config={result.config} />
                  </div>
                  <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                    <EquityCurve equity={result.equity_curve} initialCapital={result.config.initial_capital} />
                  </div>
                  <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                    <DrawdownChart equity={result.equity_curve} />
                  </div>
                  {result.walk_forward_windows.length > 0 && (
                    <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                      <div style={{ color: '#e6edf3', fontWeight: 600, fontSize: 13, marginBottom: 8 }}>
                        Walk-Forward Windows ({result.walk_forward_windows.length})
                      </div>
                      <div style={{ overflowX: 'auto' }}>
                        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11, fontFamily: 'monospace' }}>
                          <thead>
                            <tr style={{ color: '#7d8590', borderBottom: '1px solid #30363d' }}>
                              {['Window', 'Selected Params', 'Train%', 'OOS Trades', 'Win%', 'OOS PnL', 'Sharpe', 'Max DD%'].map(h => (
                                <th key={h} style={{ padding: '4px 8px', textAlign: 'left' }}>{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {result.walk_forward_windows.map((w: Record<string, unknown>, i) => {
                              const p = (w.selected_params ?? {}) as Record<string, unknown>;
                              const stopStr = p.use_atr_stops
                                ? `TP ${p.tp_atr_mult}× / SL ${p.sl_atr_mult}× ATR`
                                : `TP ${p.tp_pct}% / SL ${p.sl_pct}%`;
                              const paramStr = p.smooth_period != null
                                ? `${stopStr} · sm ${p.smooth_period} · ema ${p.trend_period}`
                                : '—';
                              return (
                              <tr key={i} style={{ borderBottom: '1px solid #21262d' }}>
                                <td style={{ padding: '3px 8px', color: '#7d8590' }}>{i + 1}</td>
                                <td style={{ padding: '3px 8px', color: '#58a6ff' }}>{paramStr}</td>
                                <td style={{ padding: '3px 8px', color: Number(w.train_return_pct) >= 0 ? '#3fb950' : '#f85149' }}>{Number(w.train_return_pct ?? 0).toFixed(2)}%</td>
                                <td style={{ padding: '3px 8px' }}>{String(w.total_trades ?? '—')}</td>
                                <td style={{ padding: '3px 8px', color: Number(w.win_rate_pct) >= 50 ? '#3fb950' : '#f85149' }}>{Number(w.win_rate_pct ?? 0).toFixed(1)}%</td>
                                <td style={{ padding: '3px 8px', color: Number(w.total_pnl) >= 0 ? '#3fb950' : '#f85149' }}>{Number(w.total_pnl ?? 0) >= 0 ? '+' : ''}{Number(w.total_pnl ?? 0).toFixed(2)}</td>
                                <td style={{ padding: '3px 8px' }}>{Number(w.sharpe ?? 0).toFixed(2)}</td>
                                <td style={{ padding: '3px 8px', color: '#f85149' }}>{Number(w.max_drawdown_pct ?? 0).toFixed(2)}%</td>
                              </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {tab === 'candles' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                    <div style={{ color: '#e6edf3', fontWeight: 600, fontSize: 13, marginBottom: 8 }}>
                      {result.config.symbol} {result.config.timeframe} — {result.candles.length} bars · {result.signals.length} signals
                    </div>
                    <CandleChart candles={result.candles} signals={result.signals} height={380} />
                  </div>
                </div>
              )}

              {tab === 'trades' && (
                <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                  <TradeLog trades={result.trades} />
                </div>
              )}

              {tab === 'montecarlo' && (
                <MonteCarloPanel
                  initialCapital={result.config.initial_capital}
                  trades={result.trades}
                  nTrades={result.trades.length}
                  tpPct={result.config.tp_pct}
                  slPct={result.config.sl_pct}
                />
              )}

              {tab === 'replay' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  {replayCandles.length === 0 && (
                    <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 24, textAlign: 'center', color: '#7d8590', fontSize: 13 }}>
                      Press <b style={{ color: '#e6edf3' }}>Start Replay</b> in the sidebar to watch the backtest bar-by-bar.
                    </div>
                  )}
                  {replayCandles.length > 0 && (
                    <>
                      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                        <CandleChart candles={displayCandles} signals={displaySignals} height={320} />
                      </div>
                      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                        <EquityCurve equity={displayEquity} initialCapital={result.config.initial_capital} height={160} />
                      </div>
                      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
                        <TradeLog trades={displayTrades} />
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
