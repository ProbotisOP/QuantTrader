import type { Metrics } from '../types';

interface Props { metrics: Metrics; config?: { initial_capital?: number } }

function Tile({ label, value, sub, color }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 6, padding: '10px 14px', minWidth: 120 }}>
      <div style={{ color: '#7d8590', fontSize: 11, marginBottom: 4 }}>{label}</div>
      <div style={{ color: color || '#e6edf3', fontSize: 18, fontWeight: 700, fontFamily: 'monospace' }}>{value}</div>
      {sub && <div style={{ color: '#7d8590', fontSize: 10, marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

function fmt(n: number | null | undefined, decimals = 2, prefix = '') {
  if (n == null) return '—';
  return `${prefix}${n.toFixed(decimals)}`;
}
function fmtPnl(n: number | null | undefined) {
  if (n == null) return '—';
  return n >= 0 ? `+$${n.toFixed(2)}` : `-$${Math.abs(n).toFixed(2)}`;
}

export function MetricsSummary({ metrics: m }: Props) {
  const pnlColor  = (m.total_pnl ?? 0) >= 0 ? '#3fb950' : '#f85149';
  const wrColor   = (m.win_rate_pct ?? 0) >= 50 ? '#3fb950' : '#f85149';
  const ddColor   = '#f85149';

  return (
    <div>
      <div style={{ color: '#e6edf3', fontWeight: 600, marginBottom: 10, fontSize: 13 }}>Performance Summary</div>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <Tile label="Total PnL"       value={fmtPnl(m.total_pnl)}          color={pnlColor} />
        <Tile label="Return"          value={`${fmt(m.return_pct)}%`}       color={pnlColor} />
        <Tile label="Win Rate"        value={`${fmt(m.win_rate_pct)}%`}     color={wrColor}  sub={`${m.wins}W / ${m.losses}L`} />
        <Tile label="Profit Factor"   value={fmt(m.profit_factor, 2)}       color={m.profit_factor >= 1 ? '#3fb950' : '#f85149'} />
        <Tile label="Sharpe"          value={fmt(m.sharpe, 2)}              color={m.sharpe >= 1 ? '#3fb950' : '#7d8590'} />
        <Tile label="Max Drawdown"    value={`${fmt(m.max_drawdown_pct)}%`} color={ddColor}  sub={`$${fmt(m.max_drawdown_abs)}`} />
        <Tile label="Calmar"          value={m.calmar != null ? fmt(m.calmar, 2) : '∞'} />
        <Tile label="Avg Win"         value={`$${fmt(m.avg_win)}`}          color="#3fb950" />
        <Tile label="Avg Loss"        value={`$${fmt(m.avg_loss)}`}         color="#f85149" />
        <Tile label="Expectancy"      value={`$${fmt(m.expectancy, 3)}`} />
        <Tile label="Fees Paid"       value={`$${fmt(m.total_fees)}`}       color="#7d8590" />
        <Tile label="Total Trades"    value={String(m.total_trades)} />
        <Tile label="Best Trade"      value={`$${fmt(m.best_trade)}`}       color="#3fb950" />
        <Tile label="Worst Trade"     value={`-$${fmt(Math.abs(m.worst_trade))}`} color="#f85149" />
        <Tile label="Max Con. Wins"   value={String(m.max_consec_wins)} />
        <Tile label="Max Con. Losses" value={String(m.max_consec_losses)} />
        <Tile label="Final Equity"    value={`$${(m.final_equity ?? 0).toLocaleString()}`} />
        <Tile label="CAGR"            value={`${fmt(m.cagr_pct)}%`} />
      </div>
    </div>
  );
}
