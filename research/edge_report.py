"""
Does this signal have an edge? — the report that answers it with numbers.

Runs a registered strategy over real bars, labels every signal against the real
highs and lows with :mod:`quant.labeling`, and prints the only four numbers that
decide whether a strategy is tradable:

1. the **baseline** hit rate its own barrier geometry hands out for free,
2. the **breakeven** hit rate once fees and slippage are paid,
3. the **measured** hit rate with a Wilson confidence interval,
4. the **expectancy** in risk units, with a bootstrap interval and a t-statistic
   deflated by the size of the search that produced it.

A strategy passes only if the *lower* bound of (3) clears (2). Anything else is a
story about a backtest.

Split discipline mirrors :mod:`research.baseline`: TRAIN 50% / VALIDATION 25% /
TEST 25%, assigned by the entry bar of each labelled trade. Signals are generated
once over the whole frame so indicators keep their history across boundaries;
this is walk-forward reading, not four independent backtests.

Usage:
    python -m research.edge_report --timeframe 4h --bars 15000
    python -m research.edge_report --timeframe 4h --strategy vol_expansion \\
        --barriers sigma --sl-sigma 2 --rr 2 --max-bars 30
    python -m research.edge_report --timeframe 4h --grid      # honest search
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.data.loader import load_binance
from backtest.strategy import available, build
from quant.barriers import log_barriers, p_target_first
from quant.costs import CostModel
from quant.gate import Geometry, measure
from quant.labeling import EdgeStats, ohlc, summarise
from quant.stats import expected_max_t
from quant.vol import yang_zhang_sigma

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = Path(__file__).resolve().parent.parent / "charts" / "backtest_cache"


def load_frame(symbol: str, tf: str, bars: int, no_cache: bool) -> pd.DataFrame:
    """Cached bars, falling back to a parquet on disk when the network is out."""
    try:
        return load_binance(symbol, tf, bars, use_cache=not no_cache)
    except Exception as exc:                       # offline is not a failure here
        path = CACHE_DIR / f"{symbol}_{tf}_{bars}.parquet"
        if not path.exists():
            raise SystemExit(f"cannot fetch bars ({exc}) and no cache at {path}")
        print(f"! network unavailable ({type(exc).__name__}), using {path.name}")
        return pd.read_parquet(path)


def split_of(idx: int, n: int) -> str:
    if idx < int(n * 0.50):
        return "TRAIN"
    return "VALIDATION" if idx < int(n * 0.75) else "TEST"


def report_one(name: str, df: pd.DataFrame, args, sigma, *,
               rr: float, sl_sigma: float, trials: int,
               verbose: bool = True) -> dict[str, EdgeStats]:
    """Label and score one strategy across the three splits and the whole frame."""
    strat = build(name)
    signals = strat.generate(df, last_bar_closed=True)
    geom = Geometry(mode=args.barriers, sl_sigma=sl_sigma, rr=rr,
                    sl_pct=args.sl_pct, sigma_length=args.sigma_length,
                    max_bars=args.max_bars)
    cost = CostModel(fee_pct=args.fee_pct, slippage_pct=args.slippage_pct,
                     funding_pct_per_8h=args.funding_pct)
    _, trades = measure(df, signals, geom=geom, cost=cost,
                        timeframe=args.timeframe, n_trials=trials, sigma=sigma,
                        allow_overlap=args.allow_overlap)
    n = len(df)
    buckets: dict[str, list] = {"TRAIN": [], "VALIDATION": [], "TEST": []}
    for t in trades:
        buckets[split_of(t.entry_idx, n)].append(t)
    stats = {k: summarise(v, n_trials=trials) for k, v in buckets.items()}
    stats["FULL"] = summarise(trades, n_trials=trials)

    if verbose:
        geom = (f"{sl_sigma:g} sigma stop, {rr:g}:1"
                if args.barriers == "sigma"
                else f"{args.sl_pct:g}% stop, {rr:g}:1")
        print(f"\n{'=' * 78}\n{name}  ({strat.version})   {geom}   "
              f"{len(signals)} signals -> {len(trades)} non-overlapping trades\n"
              f"{'=' * 78}")
        for split in ("TRAIN", "VALIDATION", "TEST", "FULL"):
            st = stats[split]
            print(f"\n-- {split} --")
            for line in st.lines():
                print("   " + line)
    return stats


_GRID_SL = (1.0, 1.5, 2.0, 3.0)
_GRID_RR = (1.0, 1.5, 2.0, 2.5, 3.0)


def run_grid(name: str, df: pd.DataFrame, args, sigma) -> list[dict]:
    """
    Search the barrier grid and charge the search for itself.

    Every cell is a trial, so the winner is compared against
    ``expected_max_t(cells)`` — the t a coin flip reaches after the same number
    of attempts. A cell whose t does not clear that ceiling is not a discovery,
    and the TEST column is the only column allowed to confirm one.
    """
    cells = len(_GRID_SL) * len(_GRID_RR) if args.barriers == "sigma" else len(_GRID_RR)
    trials = max(cells, int(args.trials))      # --trials charges a wider search
    print(f"\n{'=' * 96}\nGRID SEARCH - {name}, {cells} cells, {trials} trials "
          f"charged, noise ceiling t = {expected_max_t(trials):.2f}\n{'=' * 96}")
    print(f"{'stop':>6} {'rr':>5} | {'n':>4} {'hit%':>7} {'base%':>7} {'edge':>7} "
          f"{'cost':>6} {'E[R]':>8} {'t':>6} {'dt':>6} | {'TEST n':>6} "
          f"{'TEST E':>8} {'TEST t':>7}")
    print("-" * 96)
    rows = []
    for sl_sigma in (_GRID_SL if args.barriers == "sigma" else (args.sl_sigma,)):
        for rr in _GRID_RR:
            st = report_one(name, df, args, sigma, rr=rr, sl_sigma=sl_sigma,
                            trials=trials, verbose=False)
            f, te = st["FULL"], st["TEST"]
            stop_lbl = f"{sl_sigma:g}s" if args.barriers == "sigma" else f"{args.sl_pct:g}%"
            print(f"{stop_lbl:>6} {rr:>5.1f} | {f.n:>4} {f.hit_rate * 100:>7.2f} "
                  f"{f.baseline * 100:>7.2f} {f.edge_pp:>+7.2f} "
                  f"{f.mean_cost_r:>6.3f} {f.mean_r:>+8.4f} {f.t:>+6.2f} "
                  f"{f.t_deflated:>+6.2f} | {te.n:>6} {te.mean_r:>+8.4f} "
                  f"{te.t:>+7.2f}")
            rows.append({"sl": sl_sigma, "rr": rr,
                         **{k: {kk: vv for kk, vv in v.__dict__.items()}
                            for k, v in st.items()}})
    good = [r for r in rows if r["FULL"]["t_deflated"] > 0
            and r["TEST"]["mean_r"] > 0]
    print("-" * 96)
    if good:
        print(f"{len(good)} of {cells} cells beat the noise ceiling AND stay "
              "positive on TEST:")
        for r in good:
            print(f"   stop {r['sl']:g} rr {r['rr']:g}: full E "
                  f"{r['FULL']['mean_r']:+.4f}R (deflated t "
                  f"{r['FULL']['t_deflated']:+.2f}), test E "
                  f"{r['TEST']['mean_r']:+.4f}R on n={r['TEST']['n']}")
    else:
        print(f"0 of {cells} cells beat the noise ceiling while staying positive "
              "on TEST. The geometry is not the problem - the signal is.")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--timeframe", default="4h")
    ap.add_argument("--bars", type=int, default=15_000)
    ap.add_argument("--strategy", default="vol_expansion",
                    help=f"one of {available()}, or 'all'")
    ap.add_argument("--barriers", choices=("fixed", "sigma"), default="fixed")
    ap.add_argument("--sl-pct", type=float, default=3.83,
                    help="fixed mode: stop distance, percent of fill")
    ap.add_argument("--rr", type=float, default=0.749,
                    help="target as a multiple of the stop distance")
    ap.add_argument("--sl-sigma", type=float, default=1.5,
                    help="sigma mode: stop distance in Yang-Zhang sigmas")
    ap.add_argument("--sigma-length", type=int, default=20)
    ap.add_argument("--max-bars", type=int, default=0,
                    help="time stop in bars; 0 means none")
    ap.add_argument("--fee-pct", type=float, default=0.04)
    ap.add_argument("--slippage-pct", type=float, default=0.02)
    ap.add_argument("--funding-pct", type=float, default=0.0,
                    help="perp funding per 8h, percent; positive means longs pay")
    ap.add_argument("--allow-overlap", action="store_true",
                    help="let trades share bars — inflates every t-statistic")
    ap.add_argument("--trials", type=int, default=1,
                    help="how many configurations were searched to get here")
    ap.add_argument("--grid", action="store_true", help="search the barrier grid")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--tag", default="edge")
    args = ap.parse_args()

    df = load_frame(args.symbol, args.timeframe, args.bars, args.no_cache)
    print(f"{len(df)} {args.timeframe} bars  {df.index[0]:%Y-%m-%d} .. "
          f"{df.index[-1]:%Y-%m-%d}  ({(df.index[-1] - df.index[0]).days} days)")
    cost = CostModel(fee_pct=args.fee_pct, slippage_pct=args.slippage_pct,
                     funding_pct_per_8h=args.funding_pct)
    print(f"costs: {cost.describe()}")
    if args.barriers == "fixed":
        c = cost.in_risk_units(args.sl_pct)
        # Baseline from the log geometry, breakeven from the price geometry: the
        # first is a first-passage probability, the second is money. Using the
        # price ratio for both printed 57.18% where the gate computes 57.99%,
        # understating the free hit rate and so overstating every edge below.
        tp_pct = args.sl_pct * args.rr
        a, b = log_barriers(100.0, 100.0 * (1 - args.sl_pct / 100.0),
                            100.0 * (1 + tp_pct / 100.0), "BUY")
        base_long = p_target_first(a, b)
        be = (1.0 + c) / (1.0 + args.rr)
        print(f"geometry: {args.sl_pct:g}% stop at {args.rr:g}:1 -> baseline "
              f"{base_long * 100:.2f}% long, cost {c:.4f}R, breakeven "
              f"{be * 100:.2f}%, so a long needs "
              f"{(be - base_long) * 100:+.2f}pp over its own coin flip just to "
              "pay for itself")

    o, h, l, c_ = ohlc(df)
    sigma = (yang_zhang_sigma(o, h, l, c_, args.sigma_length)
             if args.barriers == "sigma" else None)
    names = available() if args.strategy == "all" else [args.strategy]

    out: dict = {"args": vars(args), "strategies": {}}
    for name in names:
        if args.grid:
            out["strategies"][name] = run_grid(name, df, args, sigma)
        else:
            st = report_one(name, df, args, sigma, rr=args.rr,
                            sl_sigma=args.sl_sigma, trials=args.trials)
            out["strategies"][name] = {k: v.__dict__ for k, v in st.items()}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{args.tag}_{args.symbol}_{args.timeframe}_{args.bars}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
