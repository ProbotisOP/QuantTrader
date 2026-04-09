import type { BacktestResult, RunRequest } from '../types';

const BASE = '/api/backtest';

async function post<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ error: r.statusText }));
    throw new Error(err.error || r.statusText);
  }
  return r.json();
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(r.statusText);
  return r.json();
}

export const api = {
  runBacktest:       (req: RunRequest) => post<BacktestResult>(`${BASE}/run`, req),
  runWalkForward:    (req: RunRequest) => post<BacktestResult>(`${BASE}/run_walkforward`, req),
  getResult:         ()               => get<BacktestResult>(`${BASE}/result`),
  getStatus:         ()               => get<{ has_result: boolean; replay: { state: string; current_bar: number; total_bars: number; speed: number } }>(`${BASE}/status`),

  replayStart:  ()    => post<{ ok: boolean }>(`${BASE}/replay/start`),
  replayPause:  ()    => post<{ ok: boolean }>(`${BASE}/replay/pause`),
  replayResume: ()    => post<{ ok: boolean }>(`${BASE}/replay/resume`),
  replayStop:   ()    => post<{ ok: boolean }>(`${BASE}/replay/stop`),
  replaySpeed:  (s: number) => post<{ ok: boolean }>(`${BASE}/replay/speed`, { speed: s }),
  replaySeek:   (i: number) => post<{ ok: boolean }>(`${BASE}/replay/seek`, { bar_index: i }),
};

// ── SSE stream helpers ─────────────────────────────────────────────────────

export interface ProgressEvent {
  stage:  'downloading' | 'loaded' | 'backtesting' | 'metrics' | 'done' | 'error';
  pct:    number;
  msg:    string;
  bar?:   number;
  total?: number;
  result?: BacktestResult;
  error?: string;
}

/**
 * POST to /run_stream and yield SSE progress events.
 * Handles chunked buffering so events split across TCP chunks are reassembled.
 */
export async function* runBacktestStream(req: RunRequest): AsyncGenerator<ProgressEvent> {
  const r = await fetch(`${BASE}/run_stream`, {
    method:  'POST',
    headers: { 'Content-Type': 'application/json' },
    body:    JSON.stringify(req),
  });

  if (!r.ok || !r.body) {
    const err = await r.json().catch(() => ({ error: r.statusText }));
    throw new Error(err.error || r.statusText);
  }

  const reader  = r.body.getReader();
  const decoder = new TextDecoder();
  let   buffer  = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    // SSE events are separated by double newlines
    const parts = buffer.split('\n\n');
    buffer = parts.pop() ?? '';

    for (const part of parts) {
      for (const line of part.split('\n')) {
        if (line.startsWith('data: ')) {
          try {
            yield JSON.parse(line.slice(6)) as ProgressEvent;
          } catch { /* skip malformed */ }
        }
      }
    }
  }
}

export function openReplayWS(onMessage: (data: unknown) => void): WebSocket {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/backtest/replay`);
  ws.onmessage = (e) => {
    try { onMessage(JSON.parse(e.data)); } catch { /* ignore */ }
  };
  return ws;
}
