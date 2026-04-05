"""
Pine Script v5 / v6 Executor
─────────────────────────────
Transpiles a comprehensive subset of Pine Script v5/v6 to Python.

Supports:
  TA:       rsi, ema, sma, wma, dema, tema, hma, alma, linreg, macd, bb, kc,
            atr, stoch, cci, mfi, vwap, crossover, crossunder, highest, lowest,
            highestbars, lowestbars, pivothigh, pivotlow, barssince, valuewhen,
            percentrank, change, rising, falling, cum, sum, variance, stdev,
            correlation, roc, mom, tsi, adx/dmi, gaussian_wma, gaussian_std
  Syntax:   ternary ? :, series[n] offsets, := reassignment, type declarations,
            user-defined functions (single & multi-line), for i=N to M by S,
            switch/=>, and/or → &/|
  Arrays:   array.new<T>, push, pop, get, set, size, sum, avg, max, min, sort…
  Misc:     input/input.int/float/bool/source, plot, hline, plotshape, bgcolor,
            strategy.entry/close, math.*, str.*, color.*, syminfo.*, request.security
"""
from __future__ import annotations
import re, math
import numpy as np
import pandas as pd
from types import SimpleNamespace


# ══════════════════════════════════════════════════════════════════════════════
# TA helpers
# ══════════════════════════════════════════════════════════════════════════════

def _ema(src, length: int) -> np.ndarray:
    src = np.asarray(src, float)
    n = len(src)
    out = np.full(n, np.nan)
    if length < 1 or n < length:
        return out
    k = 2.0 / (length + 1)
    valid = np.where(~np.isnan(src))[0]
    if len(valid) == 0 or n - valid[0] < length:
        return out
    s = int(valid[0])
    out[s + length - 1] = float(np.nanmean(src[s: s + length]))
    for i in range(s + length, n):
        out[i] = src[i] * k + out[i - 1] * (1 - k)
    return out

def _sma(src, length: int) -> np.ndarray:
    src = np.asarray(src, float)
    n = len(src)
    out = np.full(n, np.nan)
    for i in range(length - 1, n):
        out[i] = float(np.nanmean(src[i - length + 1: i + 1]))
    return out

def _wma(src, length: int) -> np.ndarray:
    src = np.asarray(src, float)
    n = len(src)
    out = np.full(n, np.nan)
    w = np.arange(1, length + 1, dtype=float)
    denom = w.sum()
    for i in range(length - 1, n):
        out[i] = float(np.dot(src[i - length + 1: i + 1], w) / denom)
    return out

def _dema(src, length: int) -> np.ndarray:
    e1 = _ema(src, length); return 2 * e1 - _ema(e1, length)

def _tema(src, length: int) -> np.ndarray:
    e1 = _ema(src, length); e2 = _ema(e1, length); e3 = _ema(e2, length)
    return 3 * e1 - 3 * e2 + e3

def _hma(src, length: int) -> np.ndarray:
    half = max(1, length // 2); sq = max(1, round(math.sqrt(length)))
    return _wma(2 * _wma(src, half) - _wma(src, length), sq)

def _alma(src, length: int = 9, offset: float = 0.85, sigma: float = 6.0) -> np.ndarray:
    src = np.asarray(src, float)
    n = len(src); out = np.full(n, np.nan)
    m = offset * (length - 1); s = length / sigma
    weights = np.exp(-((np.arange(length) - m) ** 2) / (2 * s * s))
    weights /= weights.sum()
    for i in range(length - 1, n):
        w = src[i - length + 1: i + 1]
        if not np.any(np.isnan(w)):
            out[i] = float(np.dot(w, weights))
    return out

def _rsi(src, length: int) -> np.ndarray:
    src = np.asarray(src, float)
    delta = np.full(len(src), np.nan); delta[1:] = np.diff(src)
    ag = _ema(np.where(delta > 0, delta, 0.0), length)
    al = _ema(np.where(delta < 0, -delta, 0.0), length)
    rs = np.where(al != 0, ag / al, 1e9)
    return np.where(np.isnan(ag) | np.isnan(al), np.nan, 100 - 100 / (1 + rs))

def _macd(src, fast: int = 12, slow: int = 26, sig: int = 9):
    src = np.asarray(src, float)
    line = _ema(src, fast) - _ema(src, slow)
    signal = _ema(np.where(np.isnan(line), 0, line), sig)
    return line, signal, line - signal

def _bb(src, length: int = 20, mult: float = 2.0):
    src = np.asarray(src, float)
    basis = _sma(src, length)
    n = len(src); std = np.full(n, np.nan)
    for i in range(length - 1, n):
        std[i] = float(np.std(src[i - length + 1: i + 1], ddof=0))
    return basis + mult * std, basis, basis - mult * std

def _atr(high, low, close, length: int = 14) -> np.ndarray:
    high, low, close = (np.asarray(x, float) for x in (high, low, close))
    n = len(close); tr = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
    return _ema(tr, length)

def _tr_arr(high, low, close) -> np.ndarray:
    high, low, close = (np.asarray(x, float) for x in (high, low, close))
    n = len(close); tr = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
    return tr

def _kc(src, high, low, close, basis_len: int = 20, mult: float = 2.0, atr_len: int = 14):
    basis = _ema(src, basis_len); atr = _atr(high, low, close, atr_len)
    return basis + mult * atr, basis, basis - mult * atr

def _stoch(src, high, low, length: int = 14) -> np.ndarray:
    src, high, low = (np.asarray(x, float) for x in (src, high, low))
    n = len(src); out = np.full(n, np.nan)
    for i in range(length - 1, n):
        lo = np.nanmin(low[i-length+1:i+1]); hi = np.nanmax(high[i-length+1:i+1])
        if hi - lo > 0:
            out[i] = (src[i] - lo) / (hi - lo) * 100
    return out

def _cci(src, length: int = 20) -> np.ndarray:
    src = np.asarray(src, float)
    n = len(src); out = np.full(n, np.nan)
    for i in range(length - 1, n):
        w = src[i-length+1:i+1]; mean = np.nanmean(w)
        mad = np.nanmean(np.abs(w - mean))
        if mad != 0:
            out[i] = (src[i] - mean) / (0.015 * mad)
    return out

def _mfi(high, low, close, volume, length: int = 14) -> np.ndarray:
    high, low, close, volume = (np.asarray(x, float) for x in (high, low, close, volume))
    tp = (high + low + close) / 3; mf = tp * volume
    n = len(close); out = np.full(n, np.nan)
    for i in range(length, n):
        pmf = sum(mf[j] for j in range(i-length, i) if tp[j] > (tp[j-1] if j > 0 else tp[j]))
        nmf = sum(mf[j] for j in range(i-length, i) if tp[j] < (tp[j-1] if j > 0 else tp[j]))
        out[i] = 100 - 100 / (1 + (pmf / nmf if nmf != 0 else 1e9))
    return out

def _vwap(high, low, close, volume) -> np.ndarray:
    tp = (np.asarray(high,float)+np.asarray(low,float)+np.asarray(close,float))/3
    cv = np.cumsum(np.asarray(volume,float))
    return np.where(cv > 0, np.cumsum(tp * np.asarray(volume,float)) / cv, np.nan)

def _crossover(a, b) -> np.ndarray:
    a, b = np.asarray(a,float), np.asarray(b,float)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1]); return out

def _crossunder(a, b) -> np.ndarray:
    a, b = np.asarray(a,float), np.asarray(b,float)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1]); return out

def _highest(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n): out[i] = float(np.nanmax(src[i-length+1:i+1]))
    return out

def _lowest(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n): out[i] = float(np.nanmin(src[i-length+1:i+1]))
    return out

def _highestbars(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n):
        out[i] = float(length - 1 - int(np.nanargmax(src[i-length+1:i+1])))
    return out

def _lowestbars(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n):
        out[i] = float(length - 1 - int(np.nanargmin(src[i-length+1:i+1])))
    return out

def _pivothigh(src, leftbars: int, rightbars: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(leftbars, n - rightbars):
        if src[i] >= np.nanmax(src[i-leftbars:i]) and src[i] >= np.nanmax(src[i+1:i+rightbars+1]):
            out[i] = src[i]
    return out

def _pivotlow(src, leftbars: int, rightbars: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(leftbars, n - rightbars):
        if src[i] <= np.nanmin(src[i-leftbars:i]) and src[i] <= np.nanmin(src[i+1:i+rightbars+1]):
            out[i] = src[i]
    return out

def _barssince(cond) -> np.ndarray:
    cond = np.asarray(cond, bool); n = len(cond); out = np.full(n, np.nan)
    last = -1
    for i in range(n):
        if cond[i]: last = i
        if last >= 0: out[i] = float(i - last)
    return out

def _valuewhen(cond, src, occurrence: int = 0) -> np.ndarray:
    cond = np.asarray(cond, bool); src = np.asarray(src, float); n = len(cond)
    out = np.full(n, np.nan)
    for i in range(n):
        cnt = 0
        for j in range(i, -1, -1):
            if cond[j]:
                if cnt == occurrence: out[i] = src[j]; break
                cnt += 1
    return out

def _percentrank(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n):
        w = src[i-length+1:i]
        if len(w): out[i] = float(np.sum(w < src[i]) / len(w) * 100)
    return out

def _change(src, length: int = 1) -> np.ndarray:
    src = np.asarray(src, float); out = np.full(len(src), np.nan)
    out[length:] = src[length:] - src[:-length]; return out

def _rising(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.zeros(n, dtype=bool)
    for i in range(length, n):
        w = src[i-length:i+1]
        if not np.any(np.isnan(w)):
            out[i] = bool(np.all(np.diff(w) > 0))
    return out

def _falling(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.zeros(n, dtype=bool)
    for i in range(length, n):
        w = src[i-length:i+1]
        if not np.any(np.isnan(w)):
            out[i] = bool(np.all(np.diff(w) < 0))
    return out

def _cum(src) -> np.ndarray:
    return np.nancumsum(np.asarray(src, float))

def _tsum(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n):
        out[i] = float(np.nansum(src[i-length+1:i+1]))
    return out

def _variance(src, length: int, biased: bool = True) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    for i in range(length-1, n):
        out[i] = float(np.nanvar(src[i-length+1:i+1], ddof=0 if biased else 1))
    return out

def _stdev(src, length: int, biased: bool = True) -> np.ndarray:
    return np.sqrt(_variance(src, length, biased))

def _correlation(src1, src2, length: int) -> np.ndarray:
    src1, src2 = np.asarray(src1,float), np.asarray(src2,float)
    n = len(src1); out = np.full(n, np.nan)
    for i in range(length-1, n):
        w1, w2 = src1[i-length+1:i+1], src2[i-length+1:i+1]
        if not (np.any(np.isnan(w1)) or np.any(np.isnan(w2))):
            out[i] = float(np.corrcoef(w1, w2)[0, 1])
    return out

def _linreg(src, length: int, offset: int = 0) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    x = np.arange(length, dtype=float)
    for i in range(length-1, n):
        w = src[i-length+1:i+1]
        if not np.any(np.isnan(w)):
            m, b = np.polyfit(x, w, 1)
            out[i] = m * (length - 1 - offset) + b
    return out

def _roc(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); out = np.full(len(src), np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        out[length:] = (src[length:] / src[:-length] - 1) * 100
    return out

def _mom(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); out = np.full(len(src), np.nan)
    out[length:] = src[length:] - src[:-length]; return out

def _tsi(src, short: int = 13, long_: int = 25) -> np.ndarray:
    src = np.asarray(src, float)
    diff = np.full(len(src), np.nan); diff[1:] = np.diff(src)
    ds = _ema(_ema(diff, long_), short)
    dsa = _ema(_ema(np.abs(diff), long_), short)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(dsa != 0, 100 * ds / dsa, np.nan)

def _adx(high, low, close, length: int = 14):
    high, low, close = (np.asarray(x, float) for x in (high, low, close))
    n = len(close)
    tr = np.full(n, np.nan); pdm = np.full(n, np.nan); ndm = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i]-low[i], abs(high[i]-close[i-1]), abs(low[i]-close[i-1]))
        up = high[i]-high[i-1]; dn = low[i-1]-low[i]
        pdm[i] = up if up > dn and up > 0 else 0
        ndm[i] = dn if dn > up and dn > 0 else 0
    atr_ = _ema(tr, length)
    pdi = 100 * _ema(pdm, length) / np.where(atr_ != 0, atr_, np.nan)
    ndi = 100 * _ema(ndm, length) / np.where(atr_ != 0, atr_, np.nan)
    dx = 100 * np.abs(pdi - ndi) / np.where((pdi + ndi) != 0, pdi + ndi, np.nan)
    return _ema(dx, length), pdi, ndi

def _gaussian_wma(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    half = (length-1)/2.0; sigma = length/6.0
    w = np.exp(-((np.arange(length)-half)**2)/(2*sigma*sigma)); w /= w.sum()
    for i in range(length-1, n):
        win = src[i-length+1:i+1][::-1]
        if not np.any(np.isnan(win)): out[i] = float(np.dot(win, w))
    return out

def _gaussian_std(src, length: int) -> np.ndarray:
    src = np.asarray(src, float); n = len(src); out = np.full(n, np.nan)
    half = (length-1)/2.0; sigma = length/6.0
    w = np.exp(-((np.arange(length)-half)**2)/(2*sigma*sigma)); w /= w.sum()
    mid = _gaussian_wma(src, length)
    for i in range(length-1, n):
        if np.isnan(mid[i]): continue
        win = src[i-length+1:i+1][::-1]
        if not np.any(np.isnan(win)):
            out[i] = float(np.sqrt(np.dot((win-mid[i])**2, w)))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Ternary  A ? B : C  →  np.where(A, B, C)
# ══════════════════════════════════════════════════════════════════════════════

def _convert_ternary(expr: str) -> str:
    """Recursively convert Pine ternary A ? B : C → np.where(A, B, C)."""
    if '?' not in expr:
        return expr
    pd = q_pos = -1
    for i, ch in enumerate(expr):
        if ch in '([{': pd += 1
        elif ch in ')]}': pd -= 1
        elif ch == '?' and pd < 0:   # pd starts at -1
            q_pos = i; break
    # restart with proper depth tracking
    depth = 0; q_pos = -1
    for i, ch in enumerate(expr):
        if ch in '([{': depth += 1
        elif ch in ')]}': depth -= 1
        elif ch == '?' and depth == 0:
            q_pos = i; break
    if q_pos == -1:
        return expr
    depth = 0; tern_depth = 1; c_pos = -1
    for i in range(q_pos + 1, len(expr)):
        ch = expr[i]
        if ch in '([{': depth += 1
        elif ch in ')]}': depth -= 1
        elif depth == 0:
            if ch == '?': tern_depth += 1
            elif ch == ':':
                tern_depth -= 1
                if tern_depth == 0: c_pos = i; break
    if c_pos == -1:
        return expr
    cond      = _convert_ternary(expr[:q_pos].strip())
    true_val  = _convert_ternary(expr[q_pos+1:c_pos].strip())
    false_val = _convert_ternary(expr[c_pos+1:].strip())
    return f'np.where({cond}, {true_val}, {false_val})'


_TERNARY_LHS_RE = re.compile(r'^(\w[\w.]*\s*(?:\[.*?\]\s*)?=(?!=)\s*)(.*)', re.DOTALL)

def _apply_ternary(line: str) -> str:
    if '?' not in line:
        return line
    stripped = line.lstrip()
    indent = line[:len(line)-len(stripped)]
    # For assignments, only convert the RHS so the LHS stays intact
    m = _TERNARY_LHS_RE.match(stripped)
    if m:
        return indent + m.group(1) + _convert_ternary(m.group(2))
    # For non-assignment expressions (function call lines, etc.) convert whole
    return indent + _convert_ternary(stripped)


# ══════════════════════════════════════════════════════════════════════════════
# Substitution table
# ══════════════════════════════════════════════════════════════════════════════

_SUBS = [
    # header/declarations
    (r'^\s*//@version.*$',                   ''),
    (r'^\s*strategy\s*\([^)]*(?:\([^)]*\)[^)]*)*\).*$', ''),
    (r'^\s*indicator\s*\([^)]*\).*$',        ''),
    (r'^\s*library\s*\([^)]*\).*$',          ''),
    # comments
    (r'//.*',                                ''),
    # type qualifiers — strip before identifier
    (r'\b(?:var|varip)\s+(?:float|int|bool|string|color|line|label|box|table|array|matrix|map)\s+', ''),
    (r'\b(?:var|varip)\s+',                  ''),
    (r'\b(?:simple|series|const)\s+(?:float|int|bool|string|color)\s+', ''),
    (r'\bfloat\s+(?=[A-Za-z_])',             ''),
    (r'\bint\s+(?=[A-Za-z_])',               ''),
    (r'\bbool\s+(?=[A-Za-z_])',              ''),
    (r'\bstring\s+(?=[A-Za-z_])',            ''),
    # v6 colon-style annotation: name: type =
    (r'(\b\w+)\s*:\s*(?:float|int|bool|string|color)\s*(?==)', r'\1'),
    # Pine keywords
    (r'\bna\b',                              'float("nan")'),
    (r'\btrue\b',                            'True'),
    (r'\bfalse\b',                           'False'),
    (r':=',                                  '='),
    # strategy
    (r'strategy\.long\b',                    '"long"'),
    (r'strategy\.short\b',                   '"short"'),
    (r'strategy\.entry\s*\(',               '__entry('),
    (r'strategy\.close\b\s*\(',             '__close('),
    (r'strategy\.close_all\s*\(',           '__close_all('),
    (r'strategy\.cancel\b\s*\(',            '__close('),
    (r'strategy\.cancel_all\s*\(',          '__close_all('),
    (r'strategy\.exit\s*\(',                '__exit('),
    (r'strategy\.position_size\b',          '0.0'),
    (r'strategy\.position_avg_price\b',     '0.0'),
    (r'strategy\.equity\b',                 '10000.0'),
    (r'strategy\.netprofit\b',              '0.0'),
    (r'strategy\.opentrades\b',             '0'),
    # ta — with optional whitespace before (
    (r'ta\.crossover\s*\(',                 '_crossover('),
    (r'ta\.crossunder\s*\(',                '_crossunder('),
    (r'ta\.rsi\s*\(',                       '_rsi('),
    (r'ta\.ema\s*\(',                       '_ema('),
    (r'ta\.sma\s*\(',                       '_sma('),
    (r'ta\.wma\s*\(',                       '_wma('),
    (r'ta\.dema\s*\(',                      '_dema('),
    (r'ta\.tema\s*\(',                      '_tema('),
    (r'ta\.hma\s*\(',                       '_hma('),
    (r'ta\.alma\s*\(',                      '_alma('),
    (r'ta\.linreg\s*\(',                    '_linreg('),
    (r'ta\.atr\s*\(',                       '__atr('),
    (r'ta\.tr\b',                           '__tr'),
    (r'ta\.vwap\b',                         '__vwap'),
    (r'ta\.highest\s*\(',                   '_highest('),
    (r'ta\.lowest\s*\(',                    '_lowest('),
    (r'ta\.highestbars\s*\(',               '_highestbars('),
    (r'ta\.lowestbars\s*\(',               '_lowestbars('),
    (r'ta\.bb\s*\(',                        '__bb('),
    (r'ta\.bbw\s*\(',                       '__bbw('),
    (r'ta\.kc\s*\(',                        '__kc('),
    (r'ta\.kcw\s*\(',                       '__kcw('),
    (r'ta\.macd\s*\(',                      '__macd('),
    (r'ta\.stoch\s*\(',                     '__stoch('),
    (r'ta\.cci\s*\(',                       '_cci('),
    (r'ta\.mfi\s*\(',                       '__mfi('),
    (r'ta\.mom\s*\(',                       '_mom('),
    (r'ta\.roc\s*\(',                       '_roc('),
    (r'ta\.tsi\s*\(',                       '_tsi('),
    (r'ta\.dmi\s*\(',                       '__dmi('),
    (r'ta\.adx\s*\(',                       '__adx_val('),
    (r'ta\.pivothigh\s*\(',                 '_pivothigh('),
    (r'ta\.pivotlow\s*\(',                  '_pivotlow('),
    (r'ta\.barssince\s*\(',                 '_barssince('),
    (r'ta\.valuewhen\s*\(',                 '_valuewhen('),
    (r'ta\.percentrank\s*\(',               '_percentrank('),
    (r'ta\.change\s*\(',                    '_change('),
    (r'ta\.rising\s*\(',                    '_rising('),
    (r'ta\.falling\s*\(',                   '_falling('),
    (r'ta\.cum\s*\(',                       '_cum('),
    (r'ta\.sum\s*\(',                       '_tsum('),
    (r'ta\.variance\s*\(',                  '_variance('),
    (r'ta\.stdev\s*\(',                     '_stdev('),
    (r'ta\.dev\s*\(',                       '_stdev('),
    (r'ta\.correlation\s*\(',               '_correlation('),
    (r'ta\.gaussian_wma\s*\(',              '_gaussian_wma('),
    (r'ta\.gaussian_std\s*\(',              '_gaussian_std('),
    # math
    (r'\bmath\.abs\s*\(',                   'np.abs('),
    (r'\bmath\.max\s*\(',                   'np.maximum('),
    (r'\bmath\.min\s*\(',                   'np.minimum('),
    (r'\bmath\.sqrt\s*\(',                  'np.sqrt('),
    (r'\bmath\.round\s*\(',                 'np.round('),
    (r'\bmath\.floor\s*\(',                 'np.floor('),
    (r'\bmath\.ceil\s*\(',                  'np.ceil('),
    (r'\bmath\.log\s*\(',                   'np.log('),
    (r'\bmath\.log10\s*\(',                 'np.log10('),
    (r'\bmath\.exp\s*\(',                   'np.exp('),
    (r'\bmath\.pow\s*\(',                   'np.power('),
    (r'\bmath\.sign\s*\(',                  'np.sign('),
    (r'\bmath\.sin\s*\(',                   'np.sin('),
    (r'\bmath\.cos\s*\(',                   'np.cos('),
    (r'\bmath\.tan\s*\(',                   'np.tan('),
    (r'\bmath\.pi\b',                       'math.pi'),
    (r'\bmath\.e\b',                        'math.e'),
    (r'\bmath\.phi\b',                      '1.6180339887'),
    # array — strip generic type param first
    (r'array\.new\s*<\s*\w+\s*>\s*\(',      '__array_new('),
    (r'array\.from\s*\(',                   '__array_from('),
    (r'array\.new_float\s*\(',              '__array_new('),
    (r'array\.new_int\s*\(',                '__array_new('),
    (r'array\.new_bool\s*\(',               '__array_new('),
    (r'array\.new_string\s*\(',             '__array_new('),
    (r'array\.push\s*\(',                   '__array_push('),
    (r'array\.pop\s*\(',                    '__array_pop('),
    (r'array\.shift\s*\(',                  '__array_shift('),
    (r'array\.unshift\s*\(',               '__array_unshift('),
    (r'array\.get\s*\(',                    '__array_get('),
    (r'array\.set\s*\(',                    '__array_set('),
    (r'array\.size\s*\(',                   '__array_size('),
    (r'array\.sum\s*\(',                    '__array_sum('),
    (r'array\.avg\s*\(',                    '__array_avg('),
    (r'array\.max\s*\(',                    '__array_max('),
    (r'array\.min\s*\(',                    '__array_min('),
    (r'array\.sort\s*\(',                   '__array_sort('),
    (r'array\.reverse\s*\(',               '__array_reverse('),
    (r'array\.includes\s*\(',              '__array_includes('),
    (r'array\.contains\s*\(',              '__array_includes('),
    (r'array\.clear\s*\(',                 '__array_clear('),
    (r'array\.copy\s*\(',                  '__array_copy('),
    (r'array\.slice\s*\(',                 '__array_slice('),
    (r'array\.insert\s*\(',               '__array_insert('),
    (r'array\.remove\s*\(',               '__array_remove('),
    (r'array\.first\s*\(',                '__array_first('),
    (r'array\.last\s*\(',                 '__array_last('),
    (r'array\.fill\s*\(',                 '__array_fill('),
    (r'array\.join\s*\(',                 '__array_join('),
    (r'array\.concat\s*\(',               '__array_concat('),
    (r'array\.indexof\s*\(',              '__array_indexof('),
    # matrix (basic)
    (r'matrix\.new\s*<\s*\w+\s*>\s*\(',   '__matrix_new('),
    (r'matrix\.get\s*\(',                 '__matrix_get('),
    (r'matrix\.set\s*\(',                 '__matrix_set('),
    (r'matrix\.rows\s*\(',                '__matrix_rows('),
    (r'matrix\.columns\s*\(',            '__matrix_cols('),
    # map (basic)
    (r'map\.new\s*<[^>]+>\s*\(',          '__map_new('),
    (r'map\.put\s*\(',                    '__map_put('),
    (r'map\.get\s*\(',                    '__map_get('),
    (r'map\.contains\s*\(',              '__map_contains('),
    (r'map\.size\s*\(',                   '__map_size('),
    # str
    (r'str\.tostring\s*\(',              '__str_ts('),
    (r'str\.tonumber\s*\(',              '__str_tn('),
    (r'str\.format\s*\(',               '__str_fmt('),
    (r'str\.length\s*\(',               '__str_len('),
    (r'str\.upper\s*\(',                '__str_upper('),
    (r'str\.lower\s*\(',                '__str_lower('),
    (r'str\.contains\s*\(',             '__str_contains('),
    (r'str\.substring\s*\(',            '__str_sub('),
    (r'str\.replace\s*\(',              '__str_replace('),
    # plot / display
    (r'\bplot\s*\(',                     '__plot('),
    (r'\bhline\s*\(',                    '__hline('),
    (r'\bbgcolor\s*\(',                  '__noop('),
    (r'\bplotshape\s*\(',               '__plotshape('),
    (r'\bplotchar\s*\(',                '__plotshape('),
    (r'\bplotarrow\s*\(',               '__plotshape('),
    (r'\bfill\s*\(',                     '__noop('),
    (r'\bbarcolor\s*\(',                 '__noop('),
    # no-op calls
    (r'\balert\s*\(',                    '__noop('),
    (r'\balertcondition\s*\(',          '__noop('),
    (r'runtime\.error\s*\(',            '__noop('),
    (r'\blabel\.new\s*\(',              '__noop('),
    (r'\blabel\.set_\w+\s*\(',         '__noop('),
    (r'\bline\.new\s*\(',               '__noop('),
    (r'\bline\.set_\w+\s*\(',          '__noop('),
    (r'\bbox\.new\s*\(',                '__noop('),
    (r'\btable\.new\s*\(',              '__noop('),
    (r'\btable\.cell\s*\(',             '__noop('),
    (r'\bpolyline\.new\s*\(',           '__noop('),
    (r'chart\.point\.\w+\s*\(',        '__noop('),
    # request.security → extract the expression argument
    (r'request\.security\s*\([^,]+,[^,]+,\s*([^,)]+)[^)]*\)', r'\1'),
    (r'request\.security_lower_tf\s*\([^)]*\)', 'close'),
    # input
    (r'\binput\.int\s*\(',              '__input_int('),
    (r'\binput\.float\s*\(',            '__input_float('),
    (r'\binput\.bool\s*\(',             '__input_bool('),
    (r'\binput\.string\s*\(',           '__input_str('),
    (r'\binput\.timeframe\s*\(',        '__input_str('),
    (r'\binput\.source\s*\(',           '__input_src('),
    (r'\binput\.color\s*\(',            '__input_str('),
    (r'\binput\.price\s*\(',            '__input_float('),
    (r'\binput\s*\(',                   '__input('),
    # display / location / style literals
    (r'\bdisplay\.\w+\b',               'None'),
    (r'\blocation\.\w+\b',              '"location"'),
    (r'\bshape\.\w+\b',                 '"shape"'),
    (r'\bsize\.\w+\b',                  '"size"'),
    (r'\bformat\.\w+\b',                '"format"'),
    (r'\border\.\w+\b',                 '"order"'),
    (r'\bscale\.\w+\b',                 '"scale"'),
    (r'\bextend\.\w+\b',                '"extend"'),
    (r'\bxloc\.\w+\b',                  '"xloc"'),
    (r'\byloc\.\w+\b',                  '"yloc"'),
    (r'\blinestyle\.\w+\b',             '"linestyle"'),
    # color
    (r'\bcolor\.red\b',                 '"#f85149"'),
    (r'\bcolor\.green\b',               '"#3fb950"'),
    (r'\bcolor\.blue\b',                '"#58a6ff"'),
    (r'\bcolor\.yellow\b',              '"#d29922"'),
    (r'\bcolor\.white\b',               '"#e6edf3"'),
    (r'\bcolor\.gray\b',                '"#7d8590"'),
    (r'\bcolor\.grey\b',                '"#7d8590"'),
    (r'\bcolor\.orange\b',              '"#f0883e"'),
    (r'\bcolor\.purple\b',              '"#bc8cff"'),
    (r'\bcolor\.black\b',               '"#000000"'),
    (r'\bcolor\.lime\b',                '"#3fb950"'),
    (r'\bcolor\.new\s*\([^)]+\)',       '"rgba(255,255,255,0.5)"'),
    (r'\bcolor\.rgb\s*\([^)]+\)',       '"rgba(255,255,255,0.5)"'),
    (r'\bcolor\.from_gradient\s*\([^)]+\)', '"rgba(255,255,255,0.5)"'),
    # syminfo / timeframe
    (r'\bsyminfo\.ticker\b',            '"BTCUSDT"'),
    (r'\bsyminfo\.tickerid\b',          '"BINANCE:BTCUSDT"'),
    (r'\bsyminfo\.currency\b',          '"USDT"'),
    (r'\bsyminfo\.mintick\b',           '0.01'),
    (r'\bsyminfo\.pointvalue\b',        '1.0'),
    (r'\bsyminfo\.timezone\b',          '"UTC"'),
    (r'\bsyminfo\.type\b',              '"crypto"'),
    (r'\btimeframe\.period\b',          '"15"'),
    (r'\btimeframe\.multiplier\b',      '15'),
    (r'\btimeframe\.isintraday\b',      'True'),
    (r'\btimeframe\.isdaily\b',         'False'),
    # bar state / misc
    (r'\bbar_index\b',                  '__bar_index'),
    (r'\blast_bar_index\b',             '__n_bars'),
    (r'\bbarstate\.islast\b',           'True'),
    (r'\bbarstate\.isfirst\b',          '(__bar_index == 0)'),
    (r'\bbarstate\.isconfirmed\b',      'True'),
    (r'\bbarstate\.isrealtime\b',       'False'),
    (r'\bbarstate\.ishistory\b',        'True'),
    (r'\btimenow\b',                    '__timenow'),
    (r'\bnz\s*\(',                      '__nz('),
    (r'\bfixnan\s*\(',                  '__nz('),
    (r'\bna\s*\(',                      '__is_na('),
    (r'\btimestamp\s*\([^)]*\)',         '0'),
    (r'\bmethod\b\s+',                  ''),   # v6 method keyword
]

# ── Compiled regex utilities ───────────────────────────────────────────────
_BLOCK_RE      = re.compile(r'^(\s*(?:if|elif|else|for|while)\b.*)(?<!:)\s*$')
_OFFSET_RE     = re.compile(r'(\w+)\[(\d+)\]')
_ASSIGN_RE     = re.compile(r'^(\s*\w[\w.]*\s*(?:\[.*?\]\s*)?=(?!=)\s*)(.+)$')
_FUNC_SINGLE_RE= re.compile(r'^(\s*)(\w+)\s*\(([^)]*)\)\s*=>\s*(\S.+)$')
_FUNC_MULTI_RE = re.compile(r'^(\s*)(\w+)\s*\(([^)]*)\)\s*=>\s*$')
_PINE_FOR_RE   = re.compile(
    r'^(\s*)for\s+(\w+)\s*=\s*(.+?)\s+to\s+(.+?)(?:\s+by\s+(.+?))?\s*$')
_PINE_FORIN_RE = re.compile(r'^(\s*)for\s+(\w+)\s+in\s+(.+)\s*$')
_SWITCH_HDR_RE = re.compile(r'^(\s*)(\w+)\s*=\s*switch(?:\s+(\w+))?\s*$')
_SWITCH_ARM_RE = re.compile(r'^(\s+)(.+?)\s*=>\s*(.+)$')
_SWITCH_DEF_RE = re.compile(r'^(\s+)=>\s*(.+)$')


def _apply_subs(line: str) -> str:
    for pat, repl in _SUBS:
        line = re.sub(pat, repl, line)
    return line


# ══════════════════════════════════════════════════════════════════════════════
# User-function extraction  (run AFTER _apply_subs so body is already Python)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_functions(lines: list[str]) -> tuple[list[str], list[str]]:
    """
    Detect and convert Pine user-defined functions to Python defs.
    Returns (remaining_lines, python_def_lines).
    """
    py_funcs: list[str] = []
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()

        # Single-line: name(params) => expr
        m = _FUNC_SINGLE_RE.match(line)
        if m and not stripped.startswith(('if ', 'elif ', 'else', 'for ', 'while ')):
            _, name, params, body = m.groups()
            py_funcs += [f'def {name}({params}):', f'    return {body.strip()}', '']
            i += 1
            continue

        # Multi-line: name(params) =>\n    body...
        m2 = _FUNC_MULTI_RE.match(line)
        if m2:
            def_indent = len(m2.group(1))
            name, params = m2.group(2), m2.group(3)
            py_funcs.append(f'def {name}({params}):')
            i += 1
            body_lines: list[str] = []
            while i < len(lines):
                bl = lines[i]; bs = bl.lstrip()
                bi = len(bl) - len(bs) if bs else 0
                if bs and bi > def_indent:
                    body_lines.append(bl); i += 1
                else:
                    break
            for j, bl in enumerate(body_lines):
                bs = bl.lstrip()
                ind = '    ' + ' ' * (len(bl) - len(bs))
                if j == len(body_lines) - 1 and not any(
                        bs.startswith(p) for p in ('return ', 'if ', 'for ', 'while ', 'def ')):
                    py_funcs.append(f'{ind}return {bs}')
                else:
                    py_funcs.append(f'{ind}{bs}')
            py_funcs.append('')
            continue

        out.append(line)
        i += 1

    return out, py_funcs


# ══════════════════════════════════════════════════════════════════════════════
# Pine  for i = N to M by S  →  Python  for i in range(N, M+1, S)
# ══════════════════════════════════════════════════════════════════════════════

def _convert_for_loops(lines: list[str]) -> list[str]:
    out = []
    for line in lines:
        m = _PINE_FOR_RE.match(line)
        if m:
            indent, var, start, end, step = m.groups()
            step_part = f', int({step})+1' if step else ''
            # range end is inclusive in Pine → end+1
            out.append(f'{indent}for {var} in range(int({start}), int({end})+1{step_part}):')
            continue
        m2 = _PINE_FORIN_RE.match(line)
        if m2:
            indent, var, iterable = m2.groups()
            out.append(f'{indent}for {var} in {iterable}:')
            continue
        out.append(line)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Pine  switch  →  nested np.where / if-elif chain
# ══════════════════════════════════════════════════════════════════════════════

def _convert_switch(lines: list[str]) -> list[str]:
    """
    Convert:
        var = switch expr
            val1 => result1
            val2 => result2
            => default
    to:
        var = np.select([expr==val1, expr==val2], [result1, result2], default=default)
    """
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _SWITCH_HDR_RE.match(line)
        if m:
            hdr_indent, lhs, subject = m.groups()
            arms: list[tuple[str, str]] = []
            default_val = 'float("nan")'
            i += 1
            while i < len(lines):
                al = lines[i]
                dm = _SWITCH_DEF_RE.match(al)
                am = _SWITCH_ARM_RE.match(al)
                if dm:
                    default_val = dm.group(2).strip(); i += 1
                elif am:
                    arm_indent, cond_val, result = am.group(1), am.group(2).strip(), am.group(3).strip()
                    if len(arm_indent) > len(hdr_indent):
                        if subject:
                            arms.append((f'{subject} == {cond_val}', result))
                        else:
                            arms.append((cond_val, result))
                        i += 1
                    else:
                        break
                else:
                    break
            if arms:
                conds   = '[' + ', '.join(a[0] for a in arms) + ']'
                results = '[' + ', '.join(a[1] for a in arms) + ']'
                out.append(f'{hdr_indent}{lhs} = np.select({conds}, {results}, default={default_val})')
            else:
                out.append(line)
            continue
        out.append(line)
        i += 1
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Logical  and / or  →  &  /  |  (numpy-safe)
# ══════════════════════════════════════════════════════════════════════════════

def _fix_logical(expr: str) -> str:
    for word, op in ((' and ', ' & '), (' or ', ' | ')):
        keyword = word.strip()
        if keyword not in expr:
            continue
        parts = re.split(r'\b' + keyword + r'\b', expr)
        if len(parts) > 1:
            expr = '(' + (')' + op + '(').join(p.strip() for p in parts) + ')'
    return expr

_ASSIGN_LHS_RE = re.compile(r'^(\s*\w[\w.]*\s*(?:\[.*?\]\s*)?=(?!=)\s*)')

def _fix_logical_lines(lines: list[str]) -> list[str]:
    out = []
    for line in lines:
        s = line.lstrip()
        if ('and' in line or 'or' in line) and not re.match(
                r'\s*(if|elif|else|for|while|def|return)\b', line):
            m = _ASSIGN_LHS_RE.match(line)
            if m:
                rhs = line[len(m.group(0)):]
                line = m.group(0) + _fix_logical(rhs)
        out.append(line)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Collapse  if cond: __entry(…)  →  __entry(…, when=(cond))
# ══════════════════════════════════════════════════════════════════════════════

_ENTRY_PREFIXES = ('__entry(', '__close(', '__close_all(', '__exit(')

def _restructure_if_blocks(lines: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.lstrip()
        indent = line[:len(line) - len(s)]
        if s.startswith('if ') and s.endswith(':'):
            cond = _fix_logical(s[3:-1].strip())
            body: list[tuple[str, str]] = []
            j = i + 1
            while j < len(lines):
                nl = lines[j]; ns = nl.lstrip()
                ni = nl[:len(nl) - len(ns)]
                if ns and len(ni) > len(indent):
                    body.append((ni, ns)); j += 1
                else:
                    break
            if body and all(any(bs.startswith(p) for p in _ENTRY_PREFIXES) for _, bs in body):
                for _, bs in body:
                    call = bs[:-1] if bs.endswith(')') else bs
                    out.append(indent + call + f', when=({cond}))')
                i = j
                continue
        out.append(line)
        i += 1
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Pine Script → Python  (main transpiler)
# ══════════════════════════════════════════════════════════════════════════════

# pre-process: collapse inRange multi-line and similar continuations
_INRANGE_RE = re.compile(r'\binRange\b\s*=[^\n]+(?:\n[ \t]+[^\n]+)*')

def _pine_to_python(code: str) -> str:
    # 0. Collapse known multi-line assignments
    code = _INRANGE_RE.sub('inRange = True', code)

    # 1. Apply substitutions line by line
    subs_lines = [_apply_subs(ln) for ln in code.splitlines()]

    # 2. Apply ternary conversion
    tern_lines = [_apply_ternary(ln) for ln in subs_lines]

    # 3. Extract user-defined functions (after subs so body is pythonic)
    body_lines, func_defs = _extract_functions(tern_lines)

    # 4. Convert Pine for loops
    body_lines = _convert_for_loops(body_lines)

    # 5. Convert switch statements
    body_lines = _convert_switch(body_lines)

    # 6. series[n] → __lag(series, n)
    body_lines = [_OFFSET_RE.sub(lambda m: f'__lag({m.group(1)}, {m.group(2)})', ln)
                  for ln in body_lines]

    # 7. Add ':' to if/elif/else/for/while lines missing it
    body_lines = [_BLOCK_RE.sub(lambda m: m.group(1) + ':', ln) for ln in body_lines]

    # 8. Fix and/or in assignment RHS
    body_lines = _fix_logical_lines(body_lines)

    # 9. Restructure if-blocks containing only strategy entries
    body_lines = _restructure_if_blocks(body_lines)

    return '\n'.join(func_defs + body_lines)


# ══════════════════════════════════════════════════════════════════════════════
# Execution sandbox
# ══════════════════════════════════════════════════════════════════════════════

def execute(code: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {"signals": [], "plots": [], "errors": ["No candle data"]}

    timestamps = [int(pd.Timestamp(t).timestamp()) for t in df.index]
    close  = df['close'].values.astype(float)
    open_  = df['open'].values.astype(float)
    high   = df['high'].values.astype(float)
    low    = df['low'].values.astype(float)
    volume = df['volume'].values.astype(float)
    n      = len(close)

    _entries: list = []
    _plots:   list = []
    _hlines:  list = []
    _errors:  list = []

    # ── sandbox helpers ────────────────────────────────────────────────────
    def __entry(label: str, direction: str = "long", when=None, **kw):
        arr = np.asarray(when, dtype=bool) if when is not None else np.ones(n, bool)
        for idx in np.where(arr)[0]:
            _entries.append((int(idx), str(direction), label))

    def __close(label: str = "", when=None, **kw):
        arr = np.asarray(when, dtype=bool) if when is not None else np.ones(n, bool)
        for idx in np.where(arr)[0]:
            _entries.append((int(idx), "close", label))

    def __close_all(**kw): pass
    def __exit(**kw): pass

    def __plot(series, title: str = "", color: str = "#58a6ff",
               linewidth: int = 1, style: str = "line", **kw):
        arr = np.asarray(series, float) if not isinstance(series, np.ndarray) else series
        if len(arr) == n:
            _plots.append({"name": title or "series", "color": color, "style": style, "data": arr})

    def __hline(value, title: str = "", color: str = "#7d8590", **kw):
        _hlines.append({"value": float(value), "title": title, "color": color})

    def __plotshape(*a, **kw): pass
    def __noop(*a, **kw): pass

    def __input(default=None, title: str = "", **kw):   return default
    def __input_int(default: int = 0, **kw):            return int(default)
    def __input_float(default: float = 0.0, **kw):      return float(default)
    def __input_bool(default: bool = True, **kw):       return bool(default)
    def __input_str(default: str = "", **kw):           return str(default)
    def __input_src(default=None, **kw):                return close if default is None else default

    def __nz(val, rep=0):
        arr = np.asarray(val, float)
        return np.where(np.isnan(arr), float(rep), arr)

    def __is_na(val):
        return np.isnan(np.asarray(val, float))

    def __lag(series, offset: int):
        arr = np.asarray(series, float)
        if offset == 0: return arr
        out = np.full(n, np.nan); out[offset:] = arr[:n - offset]; return out

    # TA wrappers that close over high/low/close/volume
    def __atr(length: int = 14):     return _atr(high, low, close, length)
    def __tr():                       return _tr_arr(high, low, close)
    def __vwap():                     return _vwap(high, low, close, volume)
    def __bb(src, length=20, mult=2.0): return _bb(np.asarray(src,float), length, mult)
    def __bbw(src, length=20, mult=2.0):
        u, b, l = _bb(np.asarray(src,float), length, mult)
        return (u - l) / b
    def __kc(src, basis_len=20, mult=2.0, atr_len=14):
        return _kc(np.asarray(src,float), high, low, close, basis_len, mult, atr_len)
    def __kcw(src, basis_len=20, mult=2.0, atr_len=14):
        u, b, l = _kc(np.asarray(src,float), high, low, close, basis_len, mult, atr_len)
        return (u - l) / b
    def __macd(src, fast=12, slow=26, sig=9): return _macd(np.asarray(src,float), fast, slow, sig)
    def __stoch(src, h, l, length=14):
        return _stoch(np.asarray(src,float), np.asarray(h,float), np.asarray(l,float), length)
    def __mfi(length=14): return _mfi(high, low, close, volume, length)
    def __dmi(length=14, smooth=14):
        adx_val, pdi, ndi = _adx(high, low, close, length); return pdi, ndi, adx_val
    def __adx_val(length=14):
        adx_val, _, _ = _adx(high, low, close, length); return adx_val

    # array helpers (backed by Python lists for mutability in loops)
    def __array_new(size=0, init=float('nan')):
        return [init] * int(size)
    def __array_from(*args):
        return list(args[0]) if len(args)==1 and hasattr(args[0],'__iter__') else list(args)
    def __array_push(arr, val):    arr.append(val); return arr
    def __array_pop(arr):          return arr.pop() if arr else float('nan')
    def __array_shift(arr):        return arr.pop(0) if arr else float('nan')
    def __array_unshift(arr, val): arr.insert(0, val); return arr
    def __array_get(arr, i):       return arr[int(i)] if 0 <= int(i) < len(arr) else float('nan')
    def __array_set(arr, i, v):    arr[int(i)] = v; return arr
    def __array_size(arr):         return len(arr)
    def __array_sum(arr):          return sum(arr)
    def __array_avg(arr):          return sum(arr)/len(arr) if arr else float('nan')
    def __array_max(arr):          return max(arr) if arr else float('nan')
    def __array_min(arr):          return min(arr) if arr else float('nan')
    def __array_sort(arr, asc=True): arr.sort(reverse=not asc); return arr
    def __array_reverse(arr):      arr.reverse(); return arr
    def __array_includes(arr, v):  return v in arr
    def __array_clear(arr):        arr.clear(); return arr
    def __array_copy(arr):         return list(arr)
    def __array_slice(arr, f, t):  return arr[int(f):int(t)]
    def __array_insert(arr, i, v): arr.insert(int(i), v); return arr
    def __array_remove(arr, i):    return arr.pop(int(i))
    def __array_first(arr):        return arr[0] if arr else float('nan')
    def __array_last(arr):         return arr[-1] if arr else float('nan')
    def __array_fill(arr, v, f=None, t=None):
        s, e = (int(f) if f is not None else 0), (int(t) if t is not None else len(arr))
        for idx in range(s, e): arr[idx] = v
        return arr
    def __array_join(arr, sep=''):  return sep.join(str(x) for x in arr)
    def __array_concat(a, b):       return a + b
    def __array_indexof(arr, v):    return arr.index(v) if v in arr else -1

    # matrix (numpy 2d)
    def __matrix_new(rows=0, cols=0, init=0.0): return np.full((int(rows),int(cols)), float(init))
    def __matrix_get(m, r, c):  return float(m[int(r), int(c)])
    def __matrix_set(m, r, c, v): m[int(r), int(c)] = v; return m
    def __matrix_rows(m):        return m.shape[0]
    def __matrix_cols(m):        return m.shape[1]

    # map (Python dict)
    def __map_new():             return {}
    def __map_put(d, k, v):      d[k] = v; return d
    def __map_get(d, k, dfl=float('nan')): return d.get(k, dfl)
    def __map_contains(d, k):    return k in d
    def __map_size(d):           return len(d)

    # str helpers
    def __str_ts(v, fmt=None):   return str(v)
    def __str_tn(s):
        try: return float(s)
        except: return float('nan')
    def __str_fmt(fmt, *args):   return fmt.format(*args)
    def __str_len(s):            return len(str(s))
    def __str_upper(s):          return str(s).upper()
    def __str_lower(s):          return str(s).lower()
    def __str_contains(s, sub):  return sub in str(s)
    def __str_sub(s, f, t=None): s=str(s); return s[int(f):int(t)] if t is not None else s[int(f):]
    def __str_replace(s, old, new): return str(s).replace(old, new, 1)

    import time as _time_mod
    _timenow = int(_time_mod.time())
    _time_series = np.array(timestamps, dtype=float)

    # ta namespace fallback — catches any ta.xxx() not caught by regex
    _ta_ns = SimpleNamespace(
        rsi=_rsi, ema=_ema, sma=_sma, wma=_wma, dema=_dema, tema=_tema,
        hma=_hma, alma=_alma, linreg=_linreg,
        atr=lambda length=14: _atr(high,low,close,length),
        tr=_tr_arr(high,low,close),
        vwap=_vwap(high,low,close,volume),
        highest=_highest, lowest=_lowest,
        highestbars=_highestbars, lowestbars=_lowestbars,
        crossover=_crossover, crossunder=_crossunder,
        pivothigh=_pivothigh, pivotlow=_pivotlow,
        barssince=_barssince, valuewhen=_valuewhen, percentrank=_percentrank,
        change=_change, rising=_rising, falling=_falling,
        cum=_cum, sum=_tsum, variance=_variance, stdev=_stdev, dev=_stdev,
        correlation=_correlation, roc=_roc, mom=_mom, tsi=_tsi,
        cci=_cci,
        bb=lambda src,length=20,mult=2.0: _bb(np.asarray(src,float),length,mult),
        kc=lambda src,bl=20,mult=2.0,al=14: _kc(np.asarray(src,float),high,low,close,bl,mult,al),
        macd=lambda src,fast=12,slow=26,sig=9: _macd(np.asarray(src,float),fast,slow,sig),
        stoch=lambda src,h,l,length=14: _stoch(np.asarray(src,float),np.asarray(h,float),np.asarray(l,float),length),
        mfi=lambda length=14: _mfi(high,low,close,volume,length),
        adx=lambda length=14: _adx(high,low,close,length)[0],
        dmi=lambda length=14,smooth=14: _adx(high,low,close,length),
        gaussian_wma=_gaussian_wma, gaussian_std=_gaussian_std,
    )

    ns: dict = {
        # series
        "close": close, "open": open_, "high": high, "low": low, "volume": volume,
        "hl2":   (high+low)/2,
        "hlc3":  (high+low+close)/3,
        "ohlc4": (open_+high+low+close)/4,
        "hl3":   (high+low+close)/3,
        # bar vars
        "__bar_index":  np.arange(n, dtype=float),
        "__n_bars":     n - 1,
        "__timenow":    _timenow,
        "__time_series":_time_series,
        # ta namespace
        "ta": _ta_ns,
        # TA functions (direct)
        "_rsi":_rsi,"_ema":_ema,"_sma":_sma,"_wma":_wma,
        "_dema":_dema,"_tema":_tema,"_hma":_hma,"_alma":_alma,"_linreg":_linreg,
        "_atr":_atr,"_cci":_cci,"_vwap":_vwap,
        "_crossover":_crossover,"_crossunder":_crossunder,
        "_highest":_highest,"_lowest":_lowest,
        "_highestbars":_highestbars,"_lowestbars":_lowestbars,
        "_pivothigh":_pivothigh,"_pivotlow":_pivotlow,
        "_barssince":_barssince,"_valuewhen":_valuewhen,"_percentrank":_percentrank,
        "_change":_change,"_rising":_rising,"_falling":_falling,
        "_cum":_cum,"_tsum":_tsum,"_variance":_variance,"_stdev":_stdev,
        "_correlation":_correlation,"_roc":_roc,"_mom":_mom,"_tsi":_tsi,
        "_gaussian_wma":_gaussian_wma,"_gaussian_std":_gaussian_std,
        # wrapped TA
        "__atr":__atr,"__tr":__tr(),"__vwap":__vwap(),"__bb":__bb,
        "__bbw":__bbw,"__kc":__kc,"__kcw":__kcw,"__macd":__macd,
        "__stoch":__stoch,"__mfi":__mfi,"__dmi":__dmi,"__adx_val":__adx_val,
        # strategy state mock
        "strategy": type("_S", (), {
            "position_size": 0.0, "long": "long", "short": "short",
            "equity": 10000.0, "netprofit": 0.0, "opentrades": 0,
        })(),
        # output collectors
        "__entry":__entry,"__close":__close,"__close_all":__close_all,"__exit":__exit,
        "__plot":__plot,"__hline":__hline,"__plotshape":__plotshape,"__noop":__noop,
        # input
        "__input":__input,"__input_int":__input_int,"__input_float":__input_float,
        "__input_bool":__input_bool,"__input_str":__input_str,"__input_src":__input_src,
        # util
        "__nz":__nz,"__is_na":__is_na,"__lag":__lag,
        # array / matrix / map
        "__array_new":__array_new,"__array_from":__array_from,
        "__array_push":__array_push,"__array_pop":__array_pop,
        "__array_shift":__array_shift,"__array_unshift":__array_unshift,
        "__array_get":__array_get,"__array_set":__array_set,
        "__array_size":__array_size,"__array_sum":__array_sum,
        "__array_avg":__array_avg,"__array_max":__array_max,"__array_min":__array_min,
        "__array_sort":__array_sort,"__array_reverse":__array_reverse,
        "__array_includes":__array_includes,"__array_clear":__array_clear,
        "__array_copy":__array_copy,"__array_slice":__array_slice,
        "__array_insert":__array_insert,"__array_remove":__array_remove,
        "__array_first":__array_first,"__array_last":__array_last,
        "__array_fill":__array_fill,"__array_join":__array_join,
        "__array_concat":__array_concat,"__array_indexof":__array_indexof,
        "__matrix_new":__matrix_new,"__matrix_get":__matrix_get,
        "__matrix_set":__matrix_set,"__matrix_rows":__matrix_rows,
        "__matrix_cols":__matrix_cols,
        "__map_new":__map_new,"__map_put":__map_put,"__map_get":__map_get,
        "__map_contains":__map_contains,"__map_size":__map_size,
        # str
        "__str_ts":__str_ts,"__str_tn":__str_tn,"__str_fmt":__str_fmt,
        "__str_len":__str_len,"__str_upper":__str_upper,"__str_lower":__str_lower,
        "__str_contains":__str_contains,"__str_sub":__str_sub,
        "__str_replace":__str_replace,
        # Python builtins
        "math":math,"np":np,"abs":abs,"max":max,"min":min,
        "round":round,"len":len,"range":range,"enumerate":enumerate,
        "int":int,"float":float,"bool":bool,"str":str,
        "list":list,"dict":dict,"True":True,"False":False,"None":None,
        "print":print,
    }

    try:
        py_code = _pine_to_python(code)
        exec(compile(py_code, "<pine>", "exec"), ns)
    except SyntaxError as e:
        _errors.append(f"Syntax error line {e.lineno}: {e.msg}")
    except Exception as e:
        _errors.append(f"Runtime error: {type(e).__name__}: {e}")

    # ── Build output ──────────────────────────────────────────────────────
    signals = []
    seen: set = set()
    for (idx, direction, label) in sorted(_entries, key=lambda x: x[0]):
        key = (idx, direction)
        if key in seen or direction == "close":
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
            plots.append({"name": p["name"], "color": p["color"],
                          "style": p["style"], "data": pts})

    for h in _hlines:
        plots.append({"name": h["title"] or f"Level {h['value']}",
                      "color": h["color"], "style": "hline",
                      "value": h["value"], "data": []})

    return {"signals": signals, "plots": plots, "errors": _errors}
