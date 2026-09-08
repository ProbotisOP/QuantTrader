"""
Baseline measurement on a fixed 3-way data split.

Run this before and after any strategy change. It prints the same metric block
for the same three spans every time, so "better" is a comparison rather than an
assertion.

Split discipline:
  TRAIN       first 50%   — parameters may be fitted here
  VALIDATION  next 25%    — used to choose between candidates
  TEST        last 25%    — touched once, at the end, and never fitted to

Usage:
    python -m research.baseline                  # cached data, default params
    python -m research.baseline --bars 20000     # refetch a longer window
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

import pandas as pd

from backtest.config import BacktestConfig
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.data.loader import load_binance
from backtest.engine.backtester import Backtester
from backtest.metrics.calculator import bars_per_year, buy_and_hold

RESULTS_DIR = Path(__file__).parent / "results"

# Metrics printed in the comparison block, in reading order.
REPORT_KEYS = [
    "total_trades", "win_rate_pct", "loss_rate_pct",
    "total_pnl", "return_pct", "expectancy", "profit_factor", "payoff_ratio",
    "avg_win", "avg_loss", "best_trade", "worst_trade",
    "max_consec_wins", "max_consec_losses",
    "sharpe", "sortino", "max_drawdown_pct", "avg_drawdown_pct",
    "recovery_factor", "cagr_pct", "calmar",
    "exposure_pct", "turnover", "total_fees", "total_slippage",
    "sample_days", "sample_is_significant",
]


def split_frame(df: pd.DataFrame, train: float = 0.50, validation: float = 0.25
                ) -> dict[str, pd.DataFrame]:
    n = len(df)
    i_train = int(n * train)
    i_val = int(n * (train + validation))
    return {
        "TRAIN": df.iloc[:i_train],
        "VALIDATION": df.iloc[i_train:i_val],
        "TEST": df.iloc[i_val:],
        "FULL": df,
    }


def evaluate(df: pd.DataFrame, cfg: BacktestConfig) -> dict:
    """Run one backtest and return its metrics dict."""
    if df.empty:
        return {}
    candles = df_to_candles(df)
    result = Backtester(cfg).run(CandleFeed(candles))
    m = dict(result.metrics)
    m["_span"] = f"{df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}"
    m["_bars"] = len(df)
    return m


def print_block(name: str, m: dict, bench: Optional[dict] = None) -> None:
    if not m:
        print(f"\n{name}: no data")
        return
    print(f"\n{'-' * 70}")
    print(f"{name}   {m.get('_span', '')}   {m.get('_bars', 0)} bars")
    print("-" * 70)
    for k in REPORT_KEYS:
        v = m.get(k)
        print(f"  {k:24s} {v}")
    b = bench or m.get("benchmark") or {}
    if b:
        print(f"  {'buy&hold return_pct':24s} {b.get('return_pct')}")
        print(f"  {'buy&hold max_dd_pct':24s} {b.get('max_drawdown_pct')}")
        print(f"  {'beats buy&hold':24s} {m.get('beats_buy_and_hold')}")
    for note in m.get("notes", []):
        print(f"  ! {note}")


def print_comparison(rows: dict[str, dict], keys: Optional[list[str]] = None) -> None:
    """Side-by-side table across splits — the only honest way to read a change."""
    keys = keys or ["total_trades", "win_rate_pct", "expectancy", "profit_factor",
                    "return_pct", "max_drawdown_pct", "sharpe", "sortino",
                    "exposure_pct", "sample_is_significant"]
    names = list(rows.keys())
    width = max(len(k) for k in keys) + 2
    print(f"\n{'metric':<{width}}" + "".join(f"{n:>16}" for n in names))
    print("-" * (width + 16 * len(names)))
    for k in keys:
        line = f"{k:<{width}}"
        for n in names:
            v = rows[n].get(k)
            line += f"{str(v):>16}"
        print(line)
    line = f"{'buy&hold return_pct':<{width}}"
    for n in names:
        line += f"{str((rows[n].get('benchmark') or {}).get('return_pct')):>16}"
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--bars", type=int, default=20_000)
    ap.add_argument("--fee-pct", type=float, default=0.04)
    ap.add_argument("--slippage-pct", type=float, default=0.02)
    ap.add_argument("--tp-pct", type=float, default=0.60)
    ap.add_argument("--sl-pct", type=float, default=0.25)
    ap.add_argument("--zero-cost", action="store_true",
                    help="also run with fees and slippage set to zero, for contrast")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--tag", default="baseline")
    args = ap.parse_args()

    df = load_binance(args.symbol, args.timeframe, args.bars, use_cache=not args.no_cache)
    print(f"loaded {len(df)} {args.timeframe} bars  "
          f"{df.index[0]:%Y-%m-%d %H:%M} -> {df.index[-1]:%Y-%m-%d %H:%M}  "
          f"({(df.index[-1] - df.index[0]).days} days)")

    cfg = BacktestConfig(
        symbol=args.symbol, timeframe=args.timeframe,
        fee_pct=args.fee_pct, slippage_pct=args.slippage_pct,
        tp_pct=args.tp_pct, sl_pct=args.sl_pct,
    )

    splits = split_frame(df)
    results = {name: evaluate(frame, cfg) for name, frame in splits.items()}

    for name in ("TRAIN", "VALIDATION", "TEST", "FULL"):
        print_block(name, results[name])

    print(f"\n{'=' * 70}\nSPLIT COMPARISON — {args.tag}\n{'=' * 70}")
    print_comparison({k: results[k] for k in ("TRAIN", "VALIDATION", "TEST", "FULL")})

    if args.zero_cost:
        free = replace(cfg, fee_pct=0.0, slippage_pct=0.0)
        zc = {name: evaluate(frame, free) for name, frame in splits.items()}
        print(f"\n{'=' * 70}\nSAME RUNS WITH ZERO FEES AND ZERO SLIPPAGE\n"
              f"(the gap between these two tables is the cost of trading)\n{'=' * 70}")
        print_comparison({k: zc[k] for k in ("TRAIN", "VALIDATION", "TEST", "FULL")})
        results["_zero_cost"] = zc

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.tag}_{args.symbol}_{args.timeframe}_{args.bars}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"config": asdict(cfg), "results": results}, f, indent=2, default=str)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
