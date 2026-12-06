import { useState, useEffect, useRef } from 'react';
import { createChart, ColorType, LineSeries } from 'lightweight-charts';
import type { IChartApi } from 'lightweight-charts';

interface Props {
  initialCapital: number;
  trades: unknown[];
  nTrades: number;
  tpPct?: number;
  slPct?: number;
}

interface MCResult {
  n_sims: number;
  n_trades: number;
  initial_capital: number;
  bootstrap: {
    curves_pct: number[][];       // [P5, P25, P50, P75, P95] each length n_trades+1
    final_hist: { bins: number[]; counts: number[] };
    dd_hist: { bins: number[]; counts: number[] };
    consec_loss_dist: Record<string, number>;
    ev_mean: number;
    ev_ci_low: number;
    ev_ci_high: number;
    ev_positive_prob: number;
    dd_p50: number; dd_p95: number; dd_p99: number;
    consec_loss_p50: number; consec_loss_p95: number;
  };
  regime: {
    transition_matrix: Record<string, Record<string, number>>;
    regime_counts: Record<string, number>;
    curves_pct: number[][];
    ev_mean: number; ev_ci_low: number; ev_ci_high: number; dd_p95: number;
  };
  fat_tail: {
    curves_pct: number[][];
    ev_mean: number; dd_p95: number; ruin_prob: number;
    slippage_scale: number; slippage_alpha: number;
  };
}

const COLORS = {
  p5:  '#f85149',
  p25: '#d29922',
  p50: '#58a6ff',
  p75: '#3fb950',
  p95: '#bc8cff',
};

const REGIME_COLORS: Record<string, string> = {
  expansion:   '#3fb950',
  neutral:     '#d29922',
  compression: '#f85149',
};

function StatCard({ label, value, sub, color }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div style={{ background: '#0d1117', border: '1px solid #30363d', borderRadius: 6, padding: '10px 14px', minWidth: 130 }}>
      <div style={{ color: '#7d8590', fontSize: 10, marginBottom: 4 }}>{label}</div>
      <div style={{ color: color ?? '#e6edf3', fontSize: 17, fontWeight: 700, fontFamily: 'monospace' }}>{value}</div>
      {sub && <div style={{ color: '#7d8590', fontSize: 10, marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

function FanChart({ curves, initialCapital, title, height = 220 }: {
  curves: number[][];
  initialCapital: number;
  title: string;
  height?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    if (!ref.current || !curves.length) return;
    const chart = createChart(ref.current, {
      layout: { background: { type: ColorType.Solid, color: '#0d1117' }, textColor: '#7d8590' },
      grid:   { vertLines: { color: '#21262d' }, horzLines: { color: '#21262d' } },
      width:  ref.current.clientWidth,
      height,
      rightPriceScale: { borderColor: '#30363d' },
      timeScale: { visible: false },
    });
    chartRef.current = chart;

    const labels = ['P5', 'P25', 'P50', 'P75', 'P95'];
    const colors  = [COLORS.p5, COLORS.p25, COLORS.p50, COLORS.p75, COLORS.p95];
    const widths  = [1, 1, 2, 1, 1];

    curves.forEach((curve, i) => {
      const series = chart.addSeries(LineSeries, {
        color:     colors[i],
        lineWidth: widths[i] as 1 | 2 | 3 | 4,
        title:     labels[i],
        priceLineVisible: false,
        lastValueVisible: i === 2,
      });
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (series as any).setData(curve.map((v, t) => ({ time: t + 1, value: v })));
    });

    // Initial capital reference line
    const ref_line = chart.addSeries(LineSeries, {
      color: '#30363d', lineWidth: 1,
      lineStyle: 2, priceLineVisible: false, lastValueVisible: false,
    });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (ref_line as any).setData(curves[0].map((_: number, t: number) => ({ time: t + 1, value: initialCapital })));

    chart.timeScale().fitContent();
    const ro = new ResizeObserver(() => {
      if (ref.current) chart.resize(ref.current.clientWidth, height);
    });
    ro.observe(ref.current);
    return () => { ro.disconnect(); chart.remove(); };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [curves]);

  return (
    <div>
      <div style={{ color: '#e6edf3', fontWeight: 600, fontSize: 12, marginBottom: 6 }}>{title}</div>
      <div style={{ display: 'flex', gap: 12, marginBottom: 6, flexWrap: 'wrap' }}>
        {(['P5','P25','P50','P75','P95'] as const).map((l, i) => (
          <span key={l} style={{ fontSize: 10, color: Object.values(COLORS)[i] }}>─ {l}</span>
        ))}
        <span style={{ fontSize: 10, color: '#30363d' }}>── Start</span>
      </div>
      <div ref={ref} style={{ width: '100%', height }} />
    </div>
  );
}

function Histogram({ bins, counts, title, color = '#58a6ff', height = 120 }: {
  bins: number[]; counts: number[]; title: string; color?: string; height?: number;
}) {
  const max = Math.max(...counts);
  return (
    <div>
      <div style={{ color: '#e6edf3', fontSize: 11, fontWeight: 600, marginBottom: 6 }}>{title}</div>
      <div style={{ display: 'flex', alignItems: 'flex-end', gap: 1, height }}>
        {counts.map((c, i) => (
          <div key={i} style={{
            flex: 1,
            height: `${max > 0 ? (c / max * 100) : 0}%`,
            background: color,
            opacity: 0.7 + (c / max) * 0.3,
            borderRadius: '2px 2px 0 0',
            minHeight: c > 0 ? 2 : 0,
          }} title={`${bins[i]?.toFixed(2)} – ${bins[i+1]?.toFixed(2)}: ${c}`} />
        ))}
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', color: '#7d8590', fontSize: 9, marginTop: 2 }}>
        <span>{bins[0]?.toFixed(1)}</span>
        <span>{bins[Math.floor(bins.length / 2)]?.toFixed(1)}</span>
        <span>{bins[bins.length - 1]?.toFixed(1)}</span>
      </div>
    </div>
  );
}

function TransitionMatrix({ matrix, counts }: {
  matrix: Record<string, Record<string, number>>;
  counts: Record<string, number>;
}) {
  const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
  const regimes = ['expansion', 'neutral', 'compression'];

  return (
    <div>
      <div style={{ color: '#e6edf3', fontWeight: 600, fontSize: 12, marginBottom: 8 }}>
        Regime Transition Matrix
        <span style={{ color: '#7d8590', fontWeight: 400, fontSize: 10, marginLeft: 8 }}>
          P(next regime | current regime)
        </span>
      </div>

      {/* Regime frequency badges */}
      <div style={{ display: 'flex', gap: 8, marginBottom: 10 }}>
        {regimes.map(r => (
          <div key={r} style={{ background: '#161b22', border: `1px solid ${REGIME_COLORS[r]}44`, borderRadius: 4, padding: '3px 8px' }}>
            <span style={{ color: REGIME_COLORS[r], fontSize: 10, fontWeight: 600 }}>{r.toUpperCase()}</span>
            <span style={{ color: '#7d8590', fontSize: 10, marginLeft: 6 }}>
              {counts[r] ?? 0} trades ({((counts[r] ?? 0) / total * 100).toFixed(0)}%)
            </span>
          </div>
        ))}
      </div>

      {/* Matrix grid */}
      <div style={{ overflowX: 'auto' }}>
        <table style={{ borderCollapse: 'collapse', fontSize: 11, fontFamily: 'monospace' }}>
          <thead>
            <tr>
              <th style={{ padding: '4px 10px', color: '#7d8590', textAlign: 'left' }}>From ↓ To →</th>
              {regimes.map(r => (
                <th key={r} style={{ padding: '4px 12px', color: REGIME_COLORS[r], textAlign: 'center' }}>
                  {r.slice(0, 3).toUpperCase()}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {regimes.map(from => (
              <tr key={from} style={{ borderBottom: '1px solid #21262d' }}>
                <td style={{ padding: '5px 10px', color: REGIME_COLORS[from], fontWeight: 600 }}>
                  {from.slice(0, 3).toUpperCase()}
                </td>
                {regimes.map(to => {
                  const prob = matrix[from]?.[to] ?? 0;
                  const intensity = Math.round(prob * 255).toString(16).padStart(2, '0');
                  return (
                    <td key={to} style={{
                      padding: '5px 12px', textAlign: 'center',
                      background: `${REGIME_COLORS[to]}${intensity}`,
                      color: prob > 0.4 ? '#e6edf3' : '#7d8590',
                      fontWeight: prob > 0.5 ? 700 : 400,
                    }}>
                      {(prob * 100).toFixed(0)}%
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ConsecLossBar({ dist, p50, p95 }: { dist: Record<string, number>; p50: number; p95: number }) {
  const entries = Object.entries(dist).map(([k, v]) => ({ streak: +k, prob: v })).sort((a, b) => a.streak - b.streak);
  const maxProb = Math.max(...entries.map(e => e.prob));
  return (
    <div>
      <div style={{ color: '#e6edf3', fontSize: 11, fontWeight: 600, marginBottom: 6 }}>
        Consecutive Loss Streak Distribution
        <span style={{ color: '#7d8590', fontWeight: 400, marginLeft: 8, fontSize: 10 }}>
          P50={p50}  P95={p95}
        </span>
      </div>
      <div style={{ display: 'flex', gap: 3, alignItems: 'flex-end', height: 80 }}>
        {entries.map(({ streak, prob }) => (
          <div key={streak} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', flex: 1 }}>
            <div style={{
              width: '100%',
              height: maxProb > 0 ? `${(prob / maxProb) * 64}px` : '2px',
              background: streak >= p95 ? '#f85149' : streak >= p50 ? '#d29922' : '#58a6ff',
              borderRadius: '2px 2px 0 0',
            }} title={`${streak} consecutive losses: ${(prob * 100).toFixed(1)}% of simulations`} />
            <div style={{ color: '#7d8590', fontSize: 9, marginTop: 2 }}>{streak}</div>
          </div>
        ))}
      </div>
      <div style={{ color: '#7d8590', fontSize: 10, marginTop: 4 }}>
        <span style={{ color: '#58a6ff' }}>■</span> below P50 &nbsp;
        <span style={{ color: '#d29922' }}>■</span> P50–P95 &nbsp;
        <span style={{ color: '#f85149' }}>■</span> above P95
      </div>
    </div>
  );
}

export function MonteCarloPanel({ initialCapital, trades, tpPct, slPct }: Props) {
  const [result, setResult] = useState<MCResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]   = useState<string | null>(null);
  const [nSims, setNSims]   = useState(10000);
  const [alpha, setAlpha]   = useState(2.5);
  const [tab, setTab]       = useState<'bootstrap' | 'regime' | 'fattail'>('bootstrap');

  async function runMC() {
    setLoading(true);
    setError(null);
    try {
      const r = await fetch('/api/backtest/montecarlo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_sims: nSims, fat_tail_alpha: alpha, tp_pct: tpPct, sl_pct: slPct }),
      });
      if (!r.ok) {
        const e = await r.json();
        throw new Error(e.error || r.statusText);
      }
      setResult(await r.json());
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  const BTN = (primary = false): React.CSSProperties => ({
    background: primary ? '#1f6feb' : '#21262d',
    border:     '1px solid ' + (primary ? '#388bfd' : '#30363d'),
    color: '#e6edf3', borderRadius: 6, padding: '6px 14px',
    cursor: 'pointer', fontSize: 12, fontWeight: 600,
  });

  const TabBtn = ({ id, label }: { id: typeof tab; label: string }) => (
    <button onClick={() => setTab(id)} style={{
      ...BTN(tab === id), padding: '4px 12px', marginRight: 4,
    }}>{label}</button>
  );

  if (trades.length < 5) {
    return (
      <div style={{ padding: 32, textAlign: 'center', color: '#7d8590', background: '#161b22', borderRadius: 8, border: '1px solid #30363d' }}>
        <div style={{ fontSize: 28, marginBottom: 8 }}>🎲</div>
        Run a backtest with ≥ 5 trades to unlock Monte Carlo analysis.
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Controls */}
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16, display: 'flex', gap: 16, alignItems: 'flex-end', flexWrap: 'wrap' }}>
        <div>
          <div style={{ color: '#7d8590', fontSize: 10, marginBottom: 4 }}>Simulations</div>
          <select value={nSims} onChange={e => setNSims(+e.target.value)}
            style={{ background: '#0d1117', border: '1px solid #30363d', color: '#e6edf3', borderRadius: 4, padding: '4px 8px', fontSize: 12 }}>
            {[1000, 5000, 10000, 25000].map(n => <option key={n} value={n}>{n.toLocaleString()}</option>)}
          </select>
        </div>
        <div>
          <div style={{ color: '#7d8590', fontSize: 10, marginBottom: 4 }}>Fat-Tail α ({alpha}) — lower = fatter</div>
          <input type="range" min={1.2} max={5} step={0.1} value={alpha}
            onChange={e => setAlpha(+e.target.value)} style={{ width: 120 }} />
        </div>
        <button style={BTN(true)} onClick={runMC} disabled={loading}>
          {loading ? '⏳ Simulating…' : `🎲 Run ${nSims.toLocaleString()} Simulations`}
        </button>
      </div>

      {error && (
        <div style={{ background: '#300', border: '1px solid #f85149', borderRadius: 6, padding: 10, color: '#f85149', fontSize: 12 }}>
          {error}
        </div>
      )}

      {loading && (
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 32, textAlign: 'center', color: '#7d8590' }}>
          <div style={{ fontSize: 22, marginBottom: 8 }}>🎲</div>
          Running {nSims.toLocaleString()} simulations…
        </div>
      )}

      {result && !loading && (
        <>
          {/* EV verdict banner */}
          <EVBanner result={result} />

          {/* Method tabs */}
          <div style={{ display: 'flex', gap: 0 }}>
            <TabBtn id="bootstrap" label="Bootstrap" />
            <TabBtn id="regime"    label="Regime-Switching" />
            <TabBtn id="fattail"   label="Fat-Tail Slippage" />
          </div>

          {tab === 'bootstrap' && <BootstrapTab result={result} initialCapital={initialCapital} />}
          {tab === 'regime'    && <RegimeTab    result={result} initialCapital={initialCapital} />}
          {tab === 'fattail'   && <FatTailTab   result={result} initialCapital={initialCapital} />}
        </>
      )}
    </div>
  );
}

function EVBanner({ result }: { result: MCResult }) {
  const b = result.bootstrap;
  const ciSpansZero = b.ev_ci_low <= 0 && b.ev_ci_high >= 0;
  const color  = ciSpansZero ? '#f85149' : b.ev_mean > 0 ? '#3fb950' : '#f85149';
  const verdict = ciSpansZero
    ? '⚠ Edge NOT statistically confirmed — CI spans zero. Refine before live deployment.'
    : b.ev_mean > 0
      ? '✅ Positive edge confirmed at 90% confidence.'
      : '❌ Negative EV — strategy loses money on average.';

  return (
    <div style={{ background: '#161b22', border: `1px solid ${color}44`, borderRadius: 8, padding: 14 }}>
      <div style={{ color, fontWeight: 700, fontSize: 13, marginBottom: 10 }}>{verdict}</div>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <StatCard label="EV per Trade"     value={`$${b.ev_mean.toFixed(4)}`}        color={b.ev_mean > 0 ? '#3fb950' : '#f85149'} />
        <StatCard label="90% CI Low"       value={`$${b.ev_ci_low.toFixed(4)}`}      color={b.ev_ci_low > 0 ? '#3fb950' : '#f85149'} />
        <StatCard label="90% CI High"      value={`$${b.ev_ci_high.toFixed(4)}`}     color={b.ev_ci_high > 0 ? '#3fb950' : '#f85149'} />
        <StatCard label="P(Profitable)"    value={`${(b.ev_positive_prob * 100).toFixed(1)}%`} color={b.ev_positive_prob > 0.5 ? '#3fb950' : '#f85149'} />
        <StatCard label="Max DD P95"       value={`${b.dd_p95.toFixed(2)}%`}         color="#f85149" sub={`P99: ${b.dd_p99.toFixed(2)}%`} />
        <StatCard label="Consec Loss P95"  value={`${b.consec_loss_p95} in a row`}   color="#d29922" sub={`P50: ${b.consec_loss_p50}`} />
        <StatCard label="Simulations"      value={result.n_sims.toLocaleString()}     color="#7d8590" sub={`${result.n_trades} trades each`} />
      </div>
    </div>
  );
}

function BootstrapTab({ result, initialCapital }: { result: MCResult; initialCapital: number }) {
  const b = result.bootstrap;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
        <FanChart curves={b.curves_pct} initialCapital={initialCapital}
          title={`Bootstrap Equity Fan — ${result.n_sims.toLocaleString()} reshuffled paths`} height={240} />
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 14 }}>
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 14 }}>
          <Histogram bins={b.final_hist.bins} counts={b.final_hist.counts}
            title="Final Equity Distribution" color="#58a6ff" />
        </div>
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 14 }}>
          <Histogram bins={b.dd_hist.bins} counts={b.dd_hist.counts}
            title="Max Drawdown Distribution %" color="#f85149" />
        </div>
        <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 14 }}>
          <ConsecLossBar dist={b.consec_loss_dist} p50={b.consec_loss_p50} p95={b.consec_loss_p95} />
        </div>
      </div>
    </div>
  );
}

function RegimeTab({ result, initialCapital }: { result: MCResult; initialCapital: number }) {
  const r = result.regime;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
        <TransitionMatrix matrix={r.transition_matrix} counts={r.regime_counts} />
      </div>
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
        <FanChart curves={r.curves_pct} initialCapital={initialCapital}
          title="Regime-Switching Equity Fan — Markov chain paths" height={220} />
      </div>
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 14, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <StatCard label="EV per Trade"  value={`$${r.ev_mean.toFixed(4)}`}      color={r.ev_mean > 0 ? '#3fb950' : '#f85149'} />
        <StatCard label="90% CI Low"    value={`$${r.ev_ci_low.toFixed(4)}`}    color={r.ev_ci_low > 0 ? '#3fb950' : '#f85149'} />
        <StatCard label="90% CI High"   value={`$${r.ev_ci_high.toFixed(4)}`}   color={r.ev_ci_high > 0 ? '#3fb950' : '#f85149'} />
        <StatCard label="Max DD P95"    value={`${r.dd_p95.toFixed(2)}%`}       color="#f85149"
          sub="Regime-aware paths" />
      </div>
    </div>
  );
}

function FatTailTab({ result, initialCapital }: { result: MCResult; initialCapital: number }) {
  const f = result.fat_tail;
  const b = result.bootstrap;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 16 }}>
        <div style={{ color: '#e6edf3', fontWeight: 600, fontSize: 12, marginBottom: 10 }}>
          Fat-Tail Slippage Simulation
          <span style={{ color: '#7d8590', fontWeight: 400, fontSize: 10, marginLeft: 8 }}>
            Pareto α={result.fat_tail.slippage_alpha}  scale={result.fat_tail.slippage_scale}
          </span>
        </div>
        <div style={{ color: '#7d8590', fontSize: 11, marginBottom: 12 }}>
          Each LOSS trade has a random extra slippage draw from a heavy-tailed Pareto distribution,
          simulating flash crashes that blow through your -0.25% SL.
        </div>
        <FanChart curves={f.curves_pct} initialCapital={initialCapital}
          title="Fat-Tail Adjusted Equity Fan" height={220} />
      </div>
      <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 14, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <StatCard label="Fat-Tail EV"      value={`$${f.ev_mean.toFixed(4)}`}    color={f.ev_mean > 0 ? '#3fb950' : '#f85149'}
          sub={`Bootstrap: $${b.ev_mean.toFixed(4)}`} />
        <StatCard label="Max DD P95"       value={`${f.dd_p95.toFixed(2)}%`}     color="#f85149"
          sub={`Bootstrap: ${b.dd_p95.toFixed(2)}%`} />
        <StatCard label="Ruin Probability" value={`${(f.ruin_prob * 100).toFixed(2)}%`}
          color={f.ruin_prob > 0.05 ? '#f85149' : '#3fb950'}
          sub="P(drawdown > 30%)" />
        <StatCard label="EV Degradation"   value={`${((f.ev_mean - b.ev_mean) / Math.abs(b.ev_mean || 1) * 100).toFixed(1)}%`}
          color="#d29922" sub="vs baseline bootstrap" />
      </div>
    </div>
  );
}
