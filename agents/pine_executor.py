"""
Pine Script Executor
────────────────────
Supports a practical subset of Pine Script v5:

Supported TA:  ta.rsi, ta.ema, ta.sma, ta.wma, ta.macd, ta.bb,
               ta.atr, ta.stoch, ta.crossover, ta.crossunder,
               ta.highest, ta.lowest, ta.vwap

Supported statements:
  - Variable assignments  (= and :=)
  - input() declarations
  - if/else blocks (simple single-line)
  - strategy.entry / strategy.close / strategy.long / strategy.short
  - plot() / hline() / bgcolor()

Output:
  signals  — list of {ts, action, price, label}
  plots    — list of {name, color, data: [{time, value}]}
  errors   — list of error strings
"""
from __future__ import annotations
import re
import ast
import math
import numpy as np
import pandas as pd
from typing import Any


# ─── TA helpers ──────────────────────────────────────────────────────────────

def _pad(arr: np.ndarray, length: int) -> np.ndarray:
    """Left-pad with NaN to fill."""
    out = np.full(length, np.nan)
    out[length - len(arr):] = arr
    return out

def _ema(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    k = 2.0 / (length + 1)
    start = np.argmax(~np.isnan(src))
    if n - start < length:
        return out
    out[start + length - 1] = np.nanmean(src[start: start + length])
    for i in range(start + length, n):
        out[i] = src[i] * k + out[i - 1] * (1 - k)
    return out

def _sma(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        out[i] = np.nanmean(src[i - length + 1: i + 1])
    return out

def _wma(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    w = np.arange(1, length + 1, dtype=float)
    denom = w.sum()
    for i in range(length - 1, n):
        out[i] = np.dot(src[i - length + 1: i + 1], w) / denom
    return out

def _rsi(src: np.ndarray, length: int) -> np.ndarray:
    delta = np.diff(src.astype(float), prepend=np.nan)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = _ema(gain, length)
    al = _ema(loss, length)
    rs = np.where(al != 0, ag / al, 1e9)
    return np.where(np.isnan(ag) | np.isnan(al), np.nan, 100 - 100 / (1 + rs))

def _macd(src: np.ndarray, fast: int = 12, slow: int = 26, sig: int = 9):
    e_fast = _ema(src, fast)
    e_slow = _ema(src, slow)
    macd_line = e_fast - e_slow
    signal_line = _ema(np.where(np.isnan(macd_line), 0, macd_line), sig)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def _bb(src: np.ndarray, length: int = 20, mult: float = 2.0):
    basis = _sma(src, length)
    n = len(src)
    stddev = np.full(n, np.nan)
    for i in range(length - 1, n):
        stddev[i] = np.std(src[i - length + 1: i + 1], ddof=0)
    upper = basis + mult * stddev
    lower = basis - mult * stddev
    return upper, basis, lower

def _atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    tr = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i - 1]),
                    abs(low[i] - close[i - 1]))
    return _ema(tr, length)

def _stoch(src: np.ndarray, high: np.ndarray, low: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        lo = np.min(low[i - length + 1: i + 1])
        hi = np.max(high[i - length + 1: i + 1])
        if hi - lo > 0:
            out[i] = (src[i] - lo) / (hi - lo) * 100
    return out

def _vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray, vol: np.ndarray) -> np.ndarray:
    tp = (high + low + close) / 3
    cum_tv = np.cumsum(tp * vol)
    cum_v  = np.cumsum(vol)
    return np.where(cum_v > 0, cum_tv / cum_v, np.nan)

def _crossover(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out

def _crossunder(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return out

def _highest(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        out[i] = np.nanmax(src[i - length + 1: i + 1])
    return out

def _lowest(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        out[i] = np.nanmin(src[i - length + 1: i + 1])
    return out


# ─── Pine→Python transpiler ───────────────────────────────────────────────────

_SUBS = [
    # Strip Pine-specific declarations (must come first)
    (r'^\s*//@version.*$',                   ''),
    (r'^\s*strategy\s*\([^)]*\).*$',         ''),
    (r'^\s*indicator\s*\([^)]*\).*$',        ''),
    # Remove Pine-specific keywords/prefixes
    (r'\bvar\s+',                            ''),
    (r'//.*',                                ''),           # strip comments
    (r'\bna\b',                              'float("nan")'),
    (r'\btrue\b',                            'True'),
    (r'\bfalse\b',                           'False'),
    (r':=',                                  '='),          # reassign
    # strategy
    (r'strategy\.long\b',                    '"long"'),
    (r'strategy\.short\b',                   '"short"'),
    (r'strategy\.entry\(',                   '__entry('),
    (r'strategy\.close\(',                   '__close('),
    (r'strategy\.close_all\(',               '__close_all('),
    # ta functions
    (r'ta\.crossover\(',                     '_crossover('),
    (r'ta\.crossunder\(',                    '_crossunder('),
    (r'ta\.rsi\(',                           '_rsi('),
    (r'ta\.ema\(',                           '_ema('),
    (r'ta\.sma\(',                           '_sma('),
    (r'ta\.wma\(',                           '_wma('),
    (r'ta\.atr\(',                           '__atr('),
    (r'ta\.vwap\b',                          '__vwap'),
    (r'ta\.highest\(',                       '_highest('),
    (r'ta\.lowest\(',                        '_lowest('),
    (r'ta\.bb\(',                            '__bb('),
    (r'ta\.macd\(',                          '__macd('),
    (r'ta\.stoch\(',                         '__stoch('),
    (r'ta\.mom\(',                           '__mom('),
    # plot / display
    (r'\bplot\(',                            '__plot('),
    (r'\bhline\(',                           '__hline('),
    (r'\bbgcolor\(',                         '__bgcolor('),
    # color
    (r'color\.red\b',                        '"#f85149"'),
    (r'color\.green\b',                      '"#3fb950"'),
    (r'color\.blue\b',                       '"#58a6ff"'),
    (r'color\.yellow\b',                     '"#d29922"'),
    (r'color\.white\b',                      '"#e6edf3"'),
    (r'color\.gray\b',                       '"#7d8590"'),
    (r'color\.orange\b',                     '"#f0883e"'),
    (r'color\.purple\b',                     '"#bc8cff"'),
    (r'color\.new\([^)]+\)',                 '"rgba(255,255,255,0.5)"'),
    # input
    (r'\binput\.int\(',                      '__input_int('),
    (r'\binput\.float\(',                    '__input_float('),
    (r'\binput\.bool\(',                     '__input_bool('),
    (r'\binput\(',                           '__input('),
    # math
    (r'\bmath\.abs\(',                       'abs('),
    (r'\bmath\.max\(',                       'max('),
    (r'\bmath\.min\(',                       'min('),
    (r'\bmath\.sqrt\(',                      'math.sqrt('),
    (r'\bmath\.round\(',                     'round('),
    (r'\bnz\(',                              '__nz('),
    # bar vars
    (r'\bbar_index\b',                       '__bar_index'),
    (r'\bbarstate\.islast\b',                'True'),
    (r'\blast_bar_index\b',                  '__n_bars'),
    # series offset [n] → call __lag(series, n)
    # handled separately
]

_OFFSET_RE = re.compile(r'(\w+)\[(\d+)\]')


_BLOCK_RE = re.compile(
    r'^(\s*(?:if|elif|else|for|while)\b.*)(?<!:)\s*$'
)

_ENTRY_CALLS = ('__entry(', '__close(', '__close_all(')


def _restructure_if_blocks(lines: list[str]) -> list[str]:
    """
    Convert:
        if <cond>:
            __entry(label, dir)
    to:
        __entry(label, dir, when=(<cond>))

    This is needed because numpy arrays can't be used as Python if-conditions.
    Only collapses blocks whose ENTIRE body consists of __entry/__close calls.
    """
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]

        if stripped.startswith('if ') and stripped.endswith(':'):
            cond = stripped[3:-1].strip()
            # collect indented body
            body: list[tuple[str, str]] = []
            j = i + 1
            while j < len(lines):
                nl = lines[j]
                ns = nl.lstrip()
                ni = nl[: len(nl) - len(ns)]
                if ns and len(ni) > len(indent):
                    body.append((ni, ns))
                    j += 1
                else:
                    break

            # Only collapse if every body line is an __entry/__close call
            if body and all(b.startswith(c) for b, c in
                            [(bs, c) for _, bs in body
                             for c in (_ENTRY_CALLS,) if bs.startswith(c)][:1]
                            or [(True,)] * 0) \
               and all(any(bs.startswith(c) for c in _ENTRY_CALLS) for _, bs in body):
                for bi, bs in body:
                    # inject when=(cond) before closing paren
                    if bs.endswith(')'):
                        out.append(indent + bs[:-1] + f', when=({cond}))')
                    else:
                        out.append(indent + bs)
                i = j
                continue

        out.append(line)
        i += 1
    return out


def _pine_to_python(code: str) -> str:
    """Transpile Pine Script to executable Python."""
    lines = []
    for raw in code.splitlines():
        line = raw
        for pat, repl in _SUBS:
            line = re.sub(pat, repl, line)
        # series[n] → __lag(series, n)
        line = _OFFSET_RE.sub(lambda m: f'__lag({m.group(1)}, {m.group(2)})', line)
        # Add ':' to if/elif/else/for/while lines that are missing it
        line = _BLOCK_RE.sub(lambda m: m.group(1) + ':', line)
        lines.append(line)
    # Convert if-cond → __entry(when=) to avoid numpy boolean ambiguity
    lines = _restructure_if_blocks(lines)
    return '\n'.join(lines)


# ─── Execution sandbox ────────────────────────────────────────────────────────

def execute(code: str, df: pd.DataFrame) -> dict:
    """
    Execute Pine Script against OHLCV DataFrame.
    Returns:
      signals  — [{ts, action, price, label}]
      plots    — [{name, color, style, data:[{time,value}]}]
      errors   — [str]
    """
    if df.empty:
        return {"signals": [], "plots": [], "errors": ["No candle data"]}

    timestamps = [int(pd.Timestamp(t).timestamp()) for t in df.index]
    close  = df['close'].values.astype(float)
    open_  = df['open'].values.astype(float)
    high   = df['high'].values.astype(float)
    low    = df['low'].values.astype(float)
    volume = df['volume'].values.astype(float)
    n      = len(close)

    # collected outputs
    _entries:  list = []   # (idx, direction, label)
    _closes:   list = []   # (idx, label)
    _plots:    list = []   # (series, title, color, style)
    _hlines:   list = []
    _errors:   list = []

    # ── sandbox helpers ───────────────────────────────────────────────────────
    def __entry(label: str, direction: str = "long", when=None, **kw):
        arr = np.asarray(when, dtype=bool) if when is not None else np.ones(n, dtype=bool)
        for i in np.where(arr)[0]:
            _entries.append((int(i), direction, label))

    def __close(label: str = "", when=None, **kw):
        arr = np.asarray(when, dtype=bool) if when is not None else np.ones(n, dtype=bool)
        for i in np.where(arr)[0]:
            _closes.append((int(i), label))

    def __close_all(**kw): pass

    def __plot(series, title: str = "", color: str = "#58a6ff",
               linewidth: int = 1, style: str = "line", **kw):
        arr = np.asarray(series, dtype=float) if not isinstance(series, np.ndarray) else series
        if len(arr) == n:
            _plots.append({"name": title or "series", "color": color,
                           "style": style, "data": arr})

    def __hline(value, title: str = "", color: str = "#7d8590", **kw):
        _hlines.append({"value": float(value), "title": title, "color": color})

    def __bgcolor(*args, **kw): pass

    def __input(default=None, title: str = "", **kw):
        return default

    def __input_int(default: int = 0, title: str = "", **kw):   return int(default)
    def __input_float(default: float = 0.0, title: str = "", **kw): return float(default)
    def __input_bool(default: bool = True, title: str = "", **kw):  return bool(default)

    def __nz(val, replacement=0):
        arr = np.asarray(val, dtype=float)
        return np.where(np.isnan(arr), float(replacement), arr)

    def __lag(series, offset: int):
        arr = np.asarray(series, dtype=float)
        if offset == 0: return arr
        out = np.full(n, np.nan)
        out[offset:] = arr[:n - offset]
        return out

    def __atr(length: int = 14):
        return _atr(high, low, close, length)

    def __vwap():
        return _vwap(high, low, close, volume)

    def __bb(src, length: int = 20, mult: float = 2.0):
        return _bb(np.asarray(src, float), length, mult)

    def __macd(src, fast: int = 12, slow: int = 26, sig: int = 9):
        return _macd(np.asarray(src, float), fast, slow, sig)

    def __stoch(src, h, l, length: int = 14):
        return _stoch(np.asarray(src, float),
                      np.asarray(h, float),
                      np.asarray(l, float), length)

    def __mom(src, length: int):
        arr = np.asarray(src, float)
        out = np.full(n, np.nan)
        out[length:] = arr[length:] - arr[:n - length]
        return out

    ns = {
        # series
        "close":   close, "open": open_, "high": high, "low": low,
        "volume":  volume,
        "hl2":     (high + low) / 2,
        "hlc3":    (high + low + close) / 3,
        "ohlc4":   (open_ + high + low + close) / 4,
        "__bar_index": np.arange(n, dtype=float),
        "__n_bars":    n - 1,
        # TA functions
        "_rsi": _rsi, "_ema": _ema, "_sma": _sma, "_wma": _wma,
        "_crossover": _crossover, "_crossunder": _crossunder,
        "_highest": _highest, "_lowest": _lowest,
        "__atr": __atr, "__vwap": __vwap,
        "__bb": __bb, "__macd": __macd, "__stoch": __stoch, "__mom": __mom,
        # output collectors
        "__entry": __entry, "__close": __close, "__close_all": __close_all,
        "__plot": __plot, "__hline": __hline, "__bgcolor": __bgcolor,
        # input helpers
        "__input": __input, "__input_int": __input_int,
        "__input_float": __input_float, "__input_bool": __input_bool,
        # util
        "__nz": __nz, "__lag": __lag,
        "math": math, "np": np, "abs": abs, "max": max, "min": min,
        "round": round, "len": len, "range": range, "True": True, "False": False,
    }

    try:
        py_code = _pine_to_python(code)
        exec(compile(py_code, "<pine>", "exec"), ns)
    except SyntaxError as e:
        _errors.append(f"Syntax error line {e.lineno}: {e.msg}")
    except Exception as e:
        _errors.append(f"Runtime error: {type(e).__name__}: {e}")

    # ── Build output ──────────────────────────────────────────────────────────
    signals = []
    seen = set()
    for (idx, direction, label) in sorted(_entries, key=lambda x: x[0]):
        key = (idx, direction)
        if key in seen:
            continue
        seen.add(key)
        if 0 <= idx < n:
            signals.append({
                "ts":     timestamps[idx],
                "action": direction.upper(),
                "price":  float(close[idx]),
                "label":  label,
            })

    plots = []
    for p in _plots:
        arr = p["data"]
        pts = [{"time": timestamps[i], "value": round(float(arr[i]), 6)}
               for i in range(n) if not np.isnan(arr[i])]
        if pts:
            plots.append({
                "name":  p["name"],
                "color": p["color"],
                "style": p["style"],
                "data":  pts,
            })

    for h in _hlines:
        plots.append({
            "name":  h["title"] or f"Level {h['value']}",
            "color": h["color"],
            "style": "hline",
            "value": h["value"],
            "data":  [],
        })

    return {"signals": signals, "plots": plots, "errors": _errors}
