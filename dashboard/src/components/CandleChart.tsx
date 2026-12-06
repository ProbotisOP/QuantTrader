import { useEffect, useRef } from 'react';
import { createChart, ColorType, CandlestickSeries, createSeriesMarkers } from 'lightweight-charts';
import type { IChartApi, ISeriesApi, CandlestickSeriesOptions, ISeriesMarkersPluginApi, SeriesMarker, Time } from 'lightweight-charts';
import type { OHLCBar, Signal } from '../types';

interface Props {
  candles: OHLCBar[];
  signals?: Signal[];
  height?: number;
}

export function CandleChart({ candles, signals = [], height = 320 }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef     = useRef<IChartApi | null>(null);
  const candleRef    = useRef<ISeriesApi<'Candlestick'> | null>(null);
  const markersRef   = useRef<ISeriesMarkersPluginApi<Time> | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      layout: { background: { type: ColorType.Solid, color: '#0d1117' }, textColor: '#7d8590' },
      grid:   { vertLines: { color: '#21262d' }, horzLines: { color: '#21262d' } },
      width:  containerRef.current.clientWidth,
      height,
      timeScale: { timeVisible: true, secondsVisible: false },
      rightPriceScale: { borderColor: '#30363d' },
      crosshair: { mode: 1 },
    });
    chartRef.current = chart;

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: '#3fb950', downColor: '#f85149',
      borderUpColor: '#3fb950', borderDownColor: '#f85149',
      wickUpColor: '#3fb950', wickDownColor: '#f85149',
    } as CandlestickSeriesOptions);
    candleRef.current = candleSeries as ISeriesApi<'Candlestick'>;
    markersRef.current = createSeriesMarkers(candleSeries, []);

    const ro = new ResizeObserver(() => {
      if (containerRef.current) chart.resize(containerRef.current.clientWidth, height);
    });
    ro.observe(containerRef.current);

    return () => {
      markersRef.current?.detach();
      markersRef.current = null;
      ro.disconnect();
      chart.remove();
    };
  }, [height]);

  useEffect(() => {
    if (!candleRef.current || candles.length === 0) return;
    const data = candles.map(c => ({ time: c.t as Time, open: c.o, high: c.h, low: c.l, close: c.c }));
    candleRef.current.setData(data);
    if (chartRef.current) chartRef.current.timeScale().fitContent();
  }, [candles]);

  useEffect(() => {
    if (!markersRef.current) return;
    const markers: SeriesMarker<Time>[] = [...signals]
      .sort((a, b) => a.ts - b.ts)
      .map(s => ({
        time:     s.ts as Time,
        position: s.action === 'BUY' ? 'belowBar' : 'aboveBar',
        color:    s.action === 'BUY' ? '#3fb950' : '#f85149',
        shape:    s.action === 'BUY' ? 'arrowUp' : 'arrowDown',
        text:     s.action,
      }));
    markersRef.current.setMarkers(markers);
  }, [signals]);

  const buySignals  = signals.filter(s => s.action === 'BUY');
  const sellSignals = signals.filter(s => s.action === 'SELL');

  return (
    <div style={{ position: 'relative' }}>
      <div ref={containerRef} style={{ width: '100%', height }} />
      {signals.length > 0 && (
        <div style={{ position: 'absolute', top: 8, right: 8, fontSize: 10, color: '#7d8590', background: '#0d1117', padding: '2px 6px', borderRadius: 4 }}>
          {buySignals.length} BUY · {sellSignals.length} SELL signals
        </div>
      )}
    </div>
  );
}
