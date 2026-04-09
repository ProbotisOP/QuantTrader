import { useEffect, useRef } from 'react';
import { useBacktestStore } from '../store/useBacktestStore';
import { api, openReplayWS } from '../api/client';
import type { ReplayBar } from '../types';

const BTN = (primary = false): React.CSSProperties => ({
  background: primary ? '#1f6feb' : '#21262d',
  border:     '1px solid ' + (primary ? '#388bfd' : '#30363d'),
  color: '#e6edf3', borderRadius: 6, padding: '5px 12px', cursor: 'pointer', fontSize: 12,
});

export function ReplayControls() {
  const {
    result, replayState, replayBar, replayTotal,
    setReplayState, appendReplayBar, resetReplay,
  } = useBacktestStore();

  const wsRef = useRef<WebSocket | null>(null);

  function closeWS() {
    if (wsRef.current) { wsRef.current.close(); wsRef.current = null; }
  }

  async function handleStart() {
    if (!result) return;
    resetReplay();
    await api.replayStart();
    setReplayState('running');

    const ws = openReplayWS((data) => {
      const msg = data as ReplayBar;
      if (msg.type === 'bar') {
        appendReplayBar(msg.candle, msg.equity, msg.signal ?? null, msg.trades ?? [], msg.bar_index, msg.total_bars);
        setReplayState(msg.state);
      }
      if (msg.type === 'done') {
        setReplayState('done');
        closeWS();
      }
    });
    wsRef.current = ws;
  }

  async function handlePause() {
    if (replayState === 'paused') {
      await api.replayResume();
      setReplayState('running');
    } else {
      await api.replayPause();
      setReplayState('paused');
    }
  }

  async function handleStop() {
    await api.replayStop();
    closeWS();
    setReplayState('idle');
  }

  useEffect(() => () => closeWS(), []);

  const progress = replayTotal > 0 ? replayBar / replayTotal * 100 : 0;
  const isActive = replayState === 'running' || replayState === 'paused';

  if (!result) return null;

  return (
    <div style={{ background: '#161b22', border: '1px solid #30363d', borderRadius: 8, padding: 12 }}>
      <div style={{ color: '#e6edf3', fontWeight: 600, fontSize: 13, marginBottom: 10 }}>Replay</div>

      <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', marginBottom: 8 }}>
        {!isActive && replayState !== 'done' && (
          <button style={BTN(true)} onClick={handleStart}>▶ Start Replay</button>
        )}
        {isActive && (
          <>
            <button style={BTN()} onClick={handlePause}>
              {replayState === 'paused' ? '▶ Resume' : '⏸ Pause'}
            </button>
            <button style={BTN()} onClick={handleStop}>⏹ Stop</button>
          </>
        )}
        {replayState === 'done' && (
          <button style={BTN(true)} onClick={handleStart}>↺ Replay Again</button>
        )}

        {/* Speed control */}
        <label style={{ color: '#7d8590', fontSize: 11, display: 'flex', alignItems: 'center', gap: 6 }}>
          Speed
          <input type="range" min={1} max={100} step={1} defaultValue={10}
            onChange={e => api.replaySpeed(+e.target.value)}
            style={{ width: 80 }}
          />
        </label>
      </div>

      {/* Progress bar */}
      <div style={{ background: '#21262d', borderRadius: 4, height: 6, overflow: 'hidden' }}>
        <div style={{ background: '#1f6feb', width: `${progress}%`, height: '100%', transition: 'width 0.1s' }} />
      </div>
      <div style={{ color: '#7d8590', fontSize: 10, marginTop: 4 }}>
        {replayState === 'idle' ? 'Press Start to replay bar by bar' :
         replayState === 'done' ? `Done — ${replayTotal} bars` :
         `Bar ${replayBar} / ${replayTotal}  (${progress.toFixed(0)}%)`}
      </div>
    </div>
  );
}
