import { useState } from 'react';
import { useBacktestStore } from '../store/useBacktestStore';
import { api, runBacktestStream } from '../api/client';

const LABEL_STYLE = { color: '#7d8590', fontSize: 11, display: 'block', marginBottom: 3 };
const INPUT_STYLE = {
  background: '#161b22', border: '1px solid #30363d', borderRadius: 4,
  color: '#e6edf3', fontSize: 12, padding: '4px 8px', width: '100%', boxSizing: 'border-box' as const,
};
const BTN = (primary = false): React.CSSProperties => ({
  background: primary ? '#1f6feb' : '#21262d',
  border:     '1px solid ' + (primary ? '#388bfd' : '#30363d'),
  color: '#e6edf3', borderRadius: 6, padding: '6px 16px', cursor: 'pointer', fontSize: 12, fontWeight: 600,
});

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div style={{ marginBottom: 10 }}>
      <label style={LABEL_STYLE}>{label}</label>
      {children}
    </div>
  );
}

export function Controls() {
  const { request, setRequest, setResult, setLoading, setProgress, setError, loading } = useBacktestStore();
  const [tab, setTab] = useState<'data' | 'strategy' | 'risk' | 'wf'>('data');

  async function handleRun(walkForward = false) {
    setLoading(true);
    setError(null);
    try {
      const req = { ...request, walk_forward: walkForward };

      if (walkForward) {
        // Walk-forward doesn't stream yet — use simple POST
        setProgress({ pct: 10, stage: 'backtesting', msg: 'Running walk-forward windows…' });
        const result = await api.runWalkForward(req);
        setResult(result);
      } else {
        // Normal backtest — use streaming with real progress
        for await (const evt of runBacktestStream(req)) {
          if (evt.stage === 'error') {
            setError(evt.error ?? evt.msg);
            return;
          }
          if (evt.stage === 'done') {
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            if (evt.result) setResult(evt.result as any);
            return;
          }
          setProgress({ pct: evt.pct, stage: evt.stage, msg: evt.msg, bar: evt.bar, total: evt.total });
        }
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  const TabBtn = ({ id, label }: { id: typeof tab; label: string }) => (
    <button
      onClick={() => setTab(id)}
      style={{ ...BTN(tab === id), marginRight: 4, padding: '4px 10px' }}
    >
      {label}
    </button>
  );

  return (
    <div style={{ background: '#0d1117', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
      <div style={{ color: '#e6edf3', fontWeight: 700, fontSize: 14, marginBottom: 12 }}>Backtest Settings</div>

      <div style={{ marginBottom: 12 }}>
        <TabBtn id="data"     label="Data" />
        <TabBtn id="strategy" label="Strategy" />
        <TabBtn id="risk"     label="Risk" />
        <TabBtn id="wf"       label="Walk-Forward" />
      </div>

      {tab === 'data' && (
        <>
          <Field label="Data Source">
            <select
              style={INPUT_STYLE}
              value={request.data_source}
              onChange={e => setRequest({ data_source: e.target.value as 'binance' | 'csv' | 'store' })}
            >
              <option value="binance">Binance REST API</option>
              <option value="store">Live In-Memory Data</option>
              <option value="csv">CSV File / URL</option>
            </select>
          </Field>
          {request.data_source === 'csv' && (
            <Field label="CSV Path or URL">
              <input style={INPUT_STYLE} value={request.csv_url} onChange={e => setRequest({ csv_url: e.target.value })} placeholder="https://... or /path/to/file.csv" />
            </Field>
          )}
          <Field label="Symbol">
            <input style={INPUT_STYLE} value={request.symbol} onChange={e => setRequest({ symbol: e.target.value })} />
          </Field>
          <Field label="Timeframe">
            <select style={INPUT_STYLE} value={request.timeframe} onChange={e => setRequest({ timeframe: e.target.value })}>
              {['1m','3m','5m','15m','1h','4h','1d'].map(tf => <option key={tf} value={tf}>{tf}</option>)}
            </select>
          </Field>
          <Field label={`Bars to load (${request.limit})`}>
            <input type="range" min={100} max={5000} step={100} value={request.limit}
              onChange={e => setRequest({ limit: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          {request.data_source === 'binance' && (
            <Field label="Cache">
              <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer' }}>
                <input type="checkbox" checked={request.force_refresh}
                  onChange={e => setRequest({ force_refresh: e.target.checked })} style={{ marginRight: 6 }} />
                Force refresh from Binance (bypass 5m cache)
              </label>
            </Field>
          )}
        </>
      )}

      {tab === 'strategy' && (
        <>
          <Field label="Stop / Target Mode">
            <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer' }}>
              <input type="checkbox" checked={request.use_atr_stops}
                onChange={e => setRequest({ use_atr_stops: e.target.checked })} style={{ marginRight: 6 }} />
              ATR-Adaptive Stops (recommended)
            </label>
          </Field>
          {request.use_atr_stops ? (
            <>
              <Field label={`TP Multiplier (${request.tp_atr_mult}× ATR)`}>
                <input type="range" min={1.5} max={8} step={0.5} value={request.tp_atr_mult}
                  onChange={e => setRequest({ tp_atr_mult: +e.target.value })} style={{ width: '100%' }} />
              </Field>
              <Field label={`SL Multiplier (${request.sl_atr_mult}× ATR)`}>
                <input type="range" min={0.5} max={4} step={0.25} value={request.sl_atr_mult}
                  onChange={e => setRequest({ sl_atr_mult: +e.target.value })} style={{ width: '100%' }} />
              </Field>
              <Field label={`ATR Period (${request.atr_period})`}>
                <input type="range" min={5} max={30} step={1} value={request.atr_period}
                  onChange={e => setRequest({ atr_period: +e.target.value })} style={{ width: '100%' }} />
              </Field>
            </>
          ) : (
            <>
              <Field label={`TP % (${request.tp_pct})`}>
                <input type="range" min={0.1} max={3} step={0.05} value={request.tp_pct}
                  onChange={e => setRequest({ tp_pct: +e.target.value })} style={{ width: '100%' }} />
              </Field>
              <Field label={`SL % (${request.sl_pct})`}>
                <input type="range" min={0.05} max={1.5} step={0.05} value={request.sl_pct}
                  onChange={e => setRequest({ sl_pct: +e.target.value })} style={{ width: '100%' }} />
              </Field>
            </>
          )}
          <Field label="Entry Filters & Confluence">
            <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer', display: 'block', marginBottom: 4 }}>
              <input type="checkbox" checked={request.use_trend_confirm}
                onChange={e => setRequest({ use_trend_confirm: e.target.checked })} style={{ marginRight: 6 }} />
              Trend Quality Gate (EMA slope + align)
            </label>
            <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer', display: 'block', marginBottom: 4 }}>
              <input type="checkbox" checked={request.use_htf_filter}
                onChange={e => setRequest({ use_htf_filter: e.target.checked })} style={{ marginRight: 6 }} />
              Higher-TF Regime Filter (4H/1D EMA50)
            </label>
            <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer', display: 'block', marginBottom: 4 }}>
              <input type="checkbox" checked={request.use_conviction_sizing}
                onChange={e => setRequest({ use_conviction_sizing: e.target.checked })} style={{ marginRight: 6 }} />
              Conviction Sizing (Taker Flow + HTF + Funding)
            </label>
            <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer', display: 'block' }}>
              <input type="checkbox" checked={request.use_funding_guard}
                onChange={e => setRequest({ use_funding_guard: e.target.checked })} style={{ marginRight: 6 }} />
              Perp Funding Crowding Veto (&gt;0.03%)
            </label>
          </Field>
          <Field label={`Anti-Climax Max Bar (${request.max_climax_atr === 0 ? 'OFF' : request.max_climax_atr + '× ATR'})`}>
            <input type="range" min={0} max={4} step={0.25} value={request.max_climax_atr}
              onChange={e => setRequest({ max_climax_atr: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>Skips exhaustion spike bars (&gt; N×ATR body) · 0 = off</span>
          </Field>
          <Field label={`EMA Smooth Period (${request.smooth_period})`}>
            <input type="range" min={3} max={30} step={1} value={request.smooth_period}
              onChange={e => setRequest({ smooth_period: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          <Field label={`Peak Lookback (${request.peak_lookback})`}>
            <input type="range" min={5} max={50} step={1} value={request.peak_lookback}
              onChange={e => setRequest({ peak_lookback: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          <Field label={`Trend EMA Period (${request.trend_period})`}>
            <input type="range" min={10} max={200} step={5} value={request.trend_period}
              onChange={e => setRequest({ trend_period: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          <Field label="Smoothing">
            <label style={{ color: '#e6edf3', fontSize: 12, cursor: 'pointer' }}>
              <input type="checkbox" checked={request.use_ema}
                onChange={e => setRequest({ use_ema: e.target.checked })} style={{ marginRight: 6 }} />
              Use EMA (uncheck for SMA)
            </label>
          </Field>
        </>
      )}

      {tab === 'risk' && (
        <>
          <Field label="Initial Capital ($)">
            <input type="number" style={INPUT_STYLE} value={request.initial_capital}
              onChange={e => setRequest({ initial_capital: +e.target.value })} />
          </Field>
          <Field label={`Risk Per Trade % (${request.risk_per_trade_pct})`}>
            <input type="range" min={0.1} max={5} step={0.1} value={request.risk_per_trade_pct}
              onChange={e => setRequest({ risk_per_trade_pct: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          <Field label={`Max Leverage (${request.max_leverage}x)`}>
            <input type="range" min={0.5} max={10} step={0.5} value={request.max_leverage}
              onChange={e => setRequest({ max_leverage: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>1x = spot (no leverage) · &gt;1x = futures margin cap</span>
          </Field>
          <Field label={`Taker Fee % (${request.fee_pct === 0 ? '0 — paper trading' : request.fee_pct})`}>
            <input type="range" min={0} max={0.2} step={0.01} value={request.fee_pct}
              onChange={e => setRequest({ fee_pct: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>0 = pure paper (matches live) · 0.04 = Binance taker</span>
          </Field>
          <Field label={`Slippage % (${request.slippage_pct === 0 ? '0 — paper trading' : request.slippage_pct})`}>
            <input type="range" min={0} max={0.1} step={0.01} value={request.slippage_pct}
              onChange={e => setRequest({ slippage_pct: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>0 = pure paper (matches live) · 0.02 = typical market</span>
          </Field>
          <Field label={`Post-Loss Cooldown (${request.cooldown_bars === 0 ? 'OFF' : request.cooldown_bars + ' bars'})`}>
            <input type="range" min={0} max={20} step={1} value={request.cooldown_bars}
              onChange={e => setRequest({ cooldown_bars: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>Pause new entries after a stop-out · 0 = off</span>
          </Field>
          <Field label={`Daily Loss Kill-Switch (${request.max_daily_loss_pct === 0 ? 'OFF' : request.max_daily_loss_pct + '%'})`}>
            <input type="range" min={0} max={10} step={0.5} value={request.max_daily_loss_pct}
              onChange={e => setRequest({ max_daily_loss_pct: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>Halt entries for rest of UTC day if daily loss hits cap</span>
          </Field>
        </>
      )}

      {tab === 'wf' && (
        <>
          <Field label={`Train Bars (${request.train_bars})`}>
            <input type="range" min={200} max={2000} step={50} value={request.train_bars}
              onChange={e => setRequest({ train_bars: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          <Field label={`Test Bars (${request.test_bars})`}>
            <input type="range" min={50} max={1000} step={50} value={request.test_bars}
              onChange={e => setRequest({ test_bars: +e.target.value })} style={{ width: '100%' }} />
          </Field>
          <Field label={`Step Bars (${request.step_bars})`}>
            <input type="range" min={50} max={500} step={50} value={request.step_bars}
              onChange={e => setRequest({ step_bars: +e.target.value })} style={{ width: '100%' }} />
            <span style={{ color: '#7d8590', fontSize: 10 }}>
              Needs ≥ {request.train_bars + request.test_bars} bars · optimizes params on train, tests strictly OOS
            </span>
          </Field>
        </>
      )}

      <div style={{ display: 'flex', gap: 8, marginTop: 16 }}>
        <button style={BTN(true)} onClick={() => handleRun(false)} disabled={loading}>
          {loading ? '⏳ Running…' : '▶ Run Backtest'}
        </button>
        <button style={BTN(false)} onClick={() => handleRun(true)} disabled={loading}>
          Walk-Forward
        </button>
      </div>
    </div>
  );
}
