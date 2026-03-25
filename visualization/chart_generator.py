"""
Visual Confirmation System
──────────────────────────
Generates interactive Plotly charts with:
  - Candlestick chart (15m)
  - EMA 20/50/200
  - VWAP
  - Volume bars
  - Support/Resistance zones
  - Trendlines / channel bounds
  - Entry / SL / TP levels
  - Breakout zones
  - Liquidity areas
  - RSI + MACD sub-panels
"""
import os
from datetime import datetime
from typing import Optional

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import config


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series):
    ema12 = _ema(series, 12)
    ema26 = _ema(series, 26)
    macd_line = ema12 - ema26
    signal_line = _ema(macd_line, 9)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def generate_chart(
    df_15m: pd.DataFrame,
    signal: dict,
    agent_outputs: dict,
    output_dir: str = config.CHART_OUTPUT_DIR,
) -> str:
    """
    Generate full trading chart with all overlays.
    Returns path to saved HTML file.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Use last 100 candles for readability
    df = df_15m.iloc[-100:].copy()
    if df.empty:
        return ""

    close = df["close"]
    x = df.index

    # Compute indicators
    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200) if len(df) >= 200 else None
    vwap = ((df["high"] + df["low"] + df["close"]) / 3 * df["volume"]).cumsum() / df["volume"].cumsum()
    rsi = _rsi(close)
    macd_line, signal_line, histogram = _macd(close)

    # Build subplot layout: price, volume, RSI, MACD
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.15, 0.15, 0.15],
        subplot_titles=("BTC/USDT 15m", "Volume", "RSI", "MACD"),
    )

    # ── CANDLESTICK ───────────────────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=x,
        open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name="BTCUSDT",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # ── EMAS ──────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=x, y=ema20, name="EMA 20", line=dict(color="#ffeb3b", width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ema50, name="EMA 50", line=dict(color="#ff9800", width=1.5)), row=1, col=1)
    if ema200 is not None:
        fig.add_trace(go.Scatter(x=x, y=ema200, name="EMA 200", line=dict(color="#e91e63", width=1.8)), row=1, col=1)

    # ── VWAP ──────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=x, y=vwap, name="VWAP", line=dict(color="#b388ff", width=1.2, dash="dot")), row=1, col=1)

    # ── SUPPORT / RESISTANCE ZONES ────────────────────────────────────────────
    structure = agent_outputs.get("structure", {})
    for level in structure.get("key_resistance", []):
        fig.add_hline(y=level, line_dash="dash", line_color="rgba(239,83,80,0.7)",
                      annotation_text=f"R {level}", annotation_position="right",
                      row=1, col=1)
    for level in structure.get("key_support", []):
        fig.add_hline(y=level, line_dash="dash", line_color="rgba(38,166,154,0.7)",
                      annotation_text=f"S {level}", annotation_position="right",
                      row=1, col=1)

    # ── LIQUIDITY ZONES ───────────────────────────────────────────────────────
    volume_out = agent_outputs.get("volume_whale", {})
    for zone in volume_out.get("liquidity_zones", []):
        fig.add_hrect(
            y0=zone["low"], y1=zone["high"],
            fillcolor="rgba(179,136,255,0.12)", line_width=0,
            annotation_text="HVN", annotation_position="right",
            row=1, col=1,
        )

    # ── CHANNEL BOUNDS ────────────────────────────────────────────────────────
    pattern_out = agent_outputs.get("pattern", {})
    channel = pattern_out.get("channel", {})
    if channel.get("detected"):
        fig.add_hline(y=channel["upper_bound"], line_dash="longdash", line_color="rgba(100,181,246,0.8)",
                      annotation_text=f"Channel High", row=1, col=1)
        fig.add_hline(y=channel["lower_bound"], line_dash="longdash", line_color="rgba(100,181,246,0.8)",
                      annotation_text=f"Channel Low", row=1, col=1)

    # ── ENTRY / SL / TP ZONES ─────────────────────────────────────────────────
    action = signal.get("signal", "WAIT")
    if action in ("LONG", "SHORT"):
        entry_zone = signal.get("entry_zone", [])
        sl = signal.get("stop_loss")
        tp1 = signal.get("take_profit", [None, None])[0]
        tp2 = signal.get("take_profit", [None, None])[1]

        if entry_zone and len(entry_zone) == 2:
            fig.add_hrect(
                y0=entry_zone[0], y1=entry_zone[1],
                fillcolor="rgba(255,235,59,0.18)", line_color="rgba(255,235,59,0.7)",
                line_width=1,
                annotation_text=f"ENTRY {'LONG' if action == 'LONG' else 'SHORT'}",
                annotation_position="right",
                row=1, col=1,
            )
        if sl:
            fig.add_hline(y=sl, line_dash="solid", line_color="rgba(239,83,80,0.9)",
                          annotation_text=f"SL {sl}", annotation_position="right",
                          row=1, col=1)
        if tp1:
            fig.add_hline(y=tp1, line_dash="dot", line_color="rgba(38,166,154,0.7)",
                          annotation_text=f"TP1 {tp1}", annotation_position="right",
                          row=1, col=1)
        if tp2:
            fig.add_hline(y=tp2, line_dash="dot", line_color="rgba(38,166,154,1.0)",
                          annotation_text=f"TP2 {tp2}", annotation_position="right",
                          row=1, col=1)

    # ── BREAKOUT ZONE ─────────────────────────────────────────────────────────
    breakout = pattern_out.get("breakout_setup", {})
    if breakout.get("setup"):
        bl = breakout.get("breakout_level")
        if bl:
            fig.add_hline(y=bl, line_dash="dashdot", line_color="rgba(255,152,0,0.9)",
                          annotation_text=f"BREAKOUT {bl}", annotation_position="right",
                          row=1, col=1)

    # ── VOLUME BARS ───────────────────────────────────────────────────────────
    vol_colors = ["#26a69a" if c >= o else "#ef5350"
                  for c, o in zip(df["close"], df["open"])]
    fig.add_trace(go.Bar(x=x, y=df["volume"], name="Volume",
                         marker_color=vol_colors, showlegend=False), row=2, col=1)

    # ── RSI ───────────────────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(x=x, y=rsi, name="RSI", line=dict(color="#7e57c2", width=1.5)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,83,80,0.5)", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="rgba(38,166,154,0.5)", row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.2)", row=3, col=1)

    # ── MACD ──────────────────────────────────────────────────────────────────
    hist_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in histogram]
    fig.add_trace(go.Bar(x=x, y=histogram, name="MACD Hist", marker_color=hist_colors, showlegend=False), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=macd_line, name="MACD", line=dict(color="#42a5f5", width=1.2)), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=signal_line, name="Signal", line=dict(color="#ef5350", width=1.2)), row=4, col=1)

    # ── LAYOUT ────────────────────────────────────────────────────────────────
    confidence = signal.get("confidence", 0)
    signal_str = signal.get("signal", "WAIT")
    rr = signal.get("risk_reward", "N/A")

    title_text = (
        f"BTC/USDT 15m — Signal: <b>{signal_str}</b> | "
        f"Confidence: <b>{confidence:.1%}</b> | R:R {rr}"
    )

    fig.update_layout(
        title=title_text,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=950,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        font=dict(size=11),
        margin=dict(l=60, r=120, t=80, b=40),
    )
    fig.update_yaxes(title_text="Price (USDT)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1, range=[0, 100])
    fig.update_yaxes(title_text="MACD", row=4, col=1)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"btc_signal_{ts}.html")
    fig.write_html(filename)

    return filename
