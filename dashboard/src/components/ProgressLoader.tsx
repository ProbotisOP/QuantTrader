import type { ProgressState } from '../store/useBacktestStore';

interface Props { progress: ProgressState }

const STAGE_LABELS: Record<string, string> = {
  start:       'Starting…',
  downloading: 'Downloading data',
  loaded:      'Data loaded',
  backtesting: 'Running backtest',
  metrics:     'Computing metrics',
  done:        'Complete',
  error:       'Error',
};

const STAGE_COLORS: Record<string, string> = {
  downloading: '#d29922',
  loaded:      '#3fb950',
  backtesting: '#58a6ff',
  metrics:     '#bc8cff',
  done:        '#3fb950',
  error:       '#f85149',
  start:       '#58a6ff',
};

export function ProgressLoader({ progress }: Props) {
  const { pct, stage, msg, bar, total } = progress;
  const color = STAGE_COLORS[stage] ?? '#58a6ff';
  const label = STAGE_LABELS[stage] ?? stage;

  return (
    <div style={{
      background: '#161b22',
      border:     `1px solid ${color}33`,
      borderRadius: 10,
      padding:    24,
      textAlign:  'center',
    }}>
      {/* Spinning icon */}
      <div style={{ marginBottom: 16, fontSize: 28 }}>
        {stage === 'downloading' && '⬇️'}
        {stage === 'loaded'      && '✅'}
        {stage === 'backtesting' && '⚙️'}
        {stage === 'metrics'     && '📊'}
        {stage === 'done'        && '✅'}
        {stage === 'error'       && '❌'}
        {stage === 'start'       && '🚀'}
      </div>

      {/* Stage label */}
      <div style={{ color, fontWeight: 700, fontSize: 13, marginBottom: 6, letterSpacing: '0.04em' }}>
        {label.toUpperCase()}
      </div>

      {/* Message */}
      <div style={{ color: '#e6edf3', fontSize: 12, marginBottom: 16, minHeight: 18 }}>
        {msg}
      </div>

      {/* Progress bar */}
      <div style={{ position: 'relative', background: '#21262d', borderRadius: 6, height: 10, overflow: 'hidden', marginBottom: 8 }}>
        <div style={{
          background:  `linear-gradient(90deg, ${color}99, ${color})`,
          width:       `${pct}%`,
          height:      '100%',
          borderRadius: 6,
          transition:  'width 0.3s ease',
          boxShadow:   `0 0 8px ${color}66`,
        }} />
        {/* Animated shimmer on active stages */}
        {stage !== 'done' && stage !== 'error' && (
          <div style={{
            position:   'absolute', top: 0, left: 0,
            width:      '60px', height: '100%',
            background: 'linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent)',
            animation:  'shimmer 1.5s infinite',
          }} />
        )}
      </div>

      {/* Percentage + bar counter */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span style={{ color, fontSize: 20, fontWeight: 700, fontFamily: 'monospace' }}>
          {pct}%
        </span>
        {bar != null && total != null && (
          <span style={{ color: '#7d8590', fontSize: 11, fontFamily: 'monospace' }}>
            bar {bar.toLocaleString()} / {total.toLocaleString()}
          </span>
        )}
      </div>

      {/* Shimmer keyframe via inline style tag */}
      <style>{`
        @keyframes shimmer {
          0%   { transform: translateX(-60px); }
          100% { transform: translateX(calc(100vw + 60px)); }
        }
      `}</style>
    </div>
  );
}
