import { useEffect, useRef } from 'react';
import { createChart, ColorType, AreaSeries } from 'lightweight-charts';
import type { IChartApi, ISeriesApi, AreaSeriesOptions } from 'lightweight-charts';
import type { EquityPoint } from '../types';

interface Props {
  equity: EquityPoint[];
  initialCapital?: number;
  height?: number;
}

export function EquityCurve({ equity, initialCapital = 10000, height = 200 }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef     = useRef<IChartApi | null>(null);
  const areaRef      = useRef<ISeriesApi<'Area'> | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      layout: { background: { type: ColorType.Solid, color: '#0d1117' }, textColor: '#7d8590' },
      grid:   { vertLines: { color: '#21262d' }, horzLines: { color: '#21262d' } },
      width:  containerRef.current.clientWidth,
      height,
      timeScale: { timeVisible: true, secondsVisible: false },
      rightPriceScale: { borderColor: '#30363d' },
    });
    chartRef.current = chart;

    const area = chart.addSeries(AreaSeries, {
      lineColor:    '#58a6ff',
      topColor:     'rgba(88,166,255,0.3)',
      bottomColor:  'rgba(88,166,255,0.02)',
      lineWidth:    1,
      priceLineVisible: false,
    } as AreaSeriesOptions);
    areaRef.current = area as ISeriesApi<'Area'>;

    const ro = new ResizeObserver(() => {
      if (containerRef.current) chart.resize(containerRef.current.clientWidth, height);
    });
    ro.observe(containerRef.current);
    return () => { ro.disconnect(); chart.remove(); };
  }, [height]);

  useEffect(() => {
    if (!areaRef.current || equity.length === 0) return;
    const data = equity.map(e => ({ time: e.ts as number, value: e.equity }));
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (areaRef.current as any).setData(data);
    if (chartRef.current) chartRef.current.timeScale().fitContent();
  }, [equity]);

  const last    = equity.at(-1)?.equity ?? initialCapital;
  const pnl     = last - initialCapital;
  const pnlPct  = (pnl / initialCapital * 100).toFixed(2);
  const color   = pnl >= 0 ? '#3fb950' : '#f85149';

  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 12, marginBottom: 6 }}>
        <span style={{ color: '#e6edf3', fontWeight: 600, fontSize: 13 }}>Equity Curve</span>
        <span style={{ color, fontSize: 12, fontFamily: 'monospace' }}>
          ${last.toLocaleString(undefined, { maximumFractionDigits: 2 })}
          &nbsp;({pnl >= 0 ? '+' : ''}{pnlPct}%)
        </span>
      </div>
      <div ref={containerRef} style={{ width: '100%', height }} />
    </div>
  );
}
