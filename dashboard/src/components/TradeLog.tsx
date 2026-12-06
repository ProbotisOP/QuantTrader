import type { Trade } from '../types';

interface Props { trades: Trade[] }

export function TradeLog({ trades }: Props) {
  const sorted = [...trades].reverse();
  return (
    <div>
      <div style={{ color: '#e6edf3', fontWeight: 600, marginBottom: 8, fontSize: 13 }}>
        Trade Log ({trades.length})
      </div>
      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11, fontFamily: 'monospace' }}>
          <thead>
            <tr style={{ color: '#7d8590', borderBottom: '1px solid #30363d' }}>
              {['#', 'Dir', 'Entry', 'Close', 'PnL', 'PnL%', 'Conv', 'Reason', 'Duration', 'Status'].map(h => (
                <th key={h} style={{ padding: '4px 8px', textAlign: 'left', whiteSpace: 'nowrap' }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.map(t => {
              const color = t.status === 'WIN' ? '#3fb950' : t.status === 'LOSS' ? '#f85149' : '#e6edf3';
              const dur = t.open_ts && t.close_ts
                ? Math.round((t.close_ts - t.open_ts) / 60) + 'm'
                : '—';
              return (
                <tr key={t.id} style={{ borderBottom: '1px solid #21262d' }}>
                  <td style={{ padding: '3px 8px', color: '#7d8590' }}>{t.id}</td>
                  <td style={{ padding: '3px 8px', color: t.direction === 'BUY' ? '#3fb950' : '#f85149', fontWeight: 600 }}>{t.direction}</td>
                  <td style={{ padding: '3px 8px', color: '#e6edf3' }}>${t.entry?.toFixed(2)}</td>
                  <td style={{ padding: '3px 8px', color: '#e6edf3' }}>{t.close_price ? `$${t.close_price.toFixed(2)}` : '—'}</td>
                  <td style={{ padding: '3px 8px', color }}>{t.pnl != null ? (t.pnl >= 0 ? `+$${t.pnl.toFixed(2)}` : `-$${Math.abs(t.pnl).toFixed(2)}`) : '—'}</td>
                  <td style={{ padding: '3px 8px', color }}>{t.pnl_pct != null ? `${t.pnl_pct.toFixed(3)}%` : '—'}</td>
                  <td style={{ padding: '3px 8px', color: '#58a6ff' }}>{t.conviction_score != null ? `${t.conviction_score}/3 (${(t.size_mult ?? 1).toFixed(2)}×)` : '—'}</td>
                  <td style={{ padding: '3px 8px', color: '#7d8590' }}>{t.close_reason || '—'}</td>
                  <td style={{ padding: '3px 8px', color: '#7d8590' }}>{dur}</td>
                  <td style={{ padding: '3px 8px', color, fontWeight: 600 }}>{t.status}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {trades.length === 0 && (
          <div style={{ color: '#7d8590', padding: 16, textAlign: 'center' }}>No trades yet</div>
        )}
      </div>
    </div>
  );
}
