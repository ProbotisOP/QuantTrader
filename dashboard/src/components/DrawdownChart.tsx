import { useEffect, useRef } from 'react';
import { createChart, ColorType, HistogramSeries } from 'lightweight-charts';
import type { IChartApi, ISeriesApi, HistogramSeriesOptions } from 'lightweight-charts';
import type { EquityPoint } from '../types';

interface Props { equity: EquityPoint[]; height?: number }

function toDrawdown(equity: EquityPoint[]): { time: number; value: number }[] {
  let peak = -Infinity;
  return equity.map(e => {
    if (e.equity > peak) peak = e.equity;
    const dd = peak > 0 ? (e.equity - peak) / peak * 100 : 0;
    return { time: e.ts, value: Math.round(dd * 100) / 100 };
  });
}

export function DrawdownChart({ equity, height = 160 }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef     = useRef<IChartApi | null>(null);
  const histRef      = useRef<ISeriesApi<'Histogram'> | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      layout: { background: { type: ColorType.Solid, color: '#0d1117' }, textColor: '#7d8590' },
      grid:   { vertLines: { color: '#21262d' }, horzLines: { color: '#21262d' } },
      width:  containerRef.current.clientWidth,
      height,
      timeScale: { timeVisible: true, secondsVisible: false },
    });
    chartRef.current = chart;

    const hist = chart.addSeries(HistogramSeries, {
      color: '#f85149',
      priceLineVisible: false,
    } as HistogramSeriesOptions);
    histRef.current = hist as ISeriesApi<'Histogram'>;

    const ro = new ResizeObserver(() => {
      if (containerRef.current) chart.resize(containerRef.current.clientWidth, height);
    });
    ro.observe(containerRef.current);
    return () => { ro.disconnect(); chart.remove(); };
  }, [height]);

  useEffect(() => {
    if (!histRef.current || equity.length === 0) return;
    const data = toDrawdown(equity);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (histRef.current as any).setData(data);
    if (chartRef.current) chartRef.current.timeScale().fitContent();
  }, [equity]);

  return (
    <div>
      <div style={{ color: '#e6edf3', fontWeight: 600, marginBottom: 6, fontSize: 13 }}>Drawdown %</div>
      <div ref={containerRef} style={{ width: '100%', height }} />
    </div>
  );
}
