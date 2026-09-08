"""
Parameter search with a fixed train / validation / test protocol.

The protocol exists to stop a grid search from lying:

  TRAIN       parameters are fitted here, and only here
  VALIDATION  candidates are screened here; anything that only worked on TRAIN
              is dropped
  TEST        evaluated exactly once, at the very end, for the single chosen
              configuration

Objective: ``expectancy_pct`` — mean net PnL per trade as a percentage of
position notional. It is independent of position sizing, so stop distances that
imply different trade sizes stay comparable, and it is already net of fees and
slippage. ``win_rate_pct`` is reported for every candidate but is never the
thing being maximised: win rate is trivially raised by widening the stop and
narrowing the target, which lowers expectancy.

Guards against fooling ourselves, all reported rather than hidden:

* ``min_trades`` floor on every split — a 90% win rate over 7 trades is noise.
* ``expectancy_t_stat`` — per-trade edge divided by its standard error. Below
  |t| = 2 the sample cannot distinguish the result from zero.
* ``survival_rate`` — the share of the TRAIN top-K that stays positive on
  VALIDATION. A low rate means the grid is fitting noise, so the "winner" is
  a lucky cell rather than a discovery.
* The full ranked grid is written to disk, so the shape of the surface is
  inspectable instead of just its peak.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import pandas as pd

from backtest.config import BacktestConfig
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.data.loader import load_binance
from backtest.engine.backtester import Backtester

RESULTS_DIR = Path(__file__).parent / "results"

# Reported for every candidate.
SUMMARY_KEYS = [
    "total_trades", "win_rate_pct", "expectancy_pct", "expectancy_pct_stderr",
    "expectancy_t_stat", "profit_factor", "payoff_ratio", "return_pct",
    "max_drawdown_pct", "sharpe", "sortino", "exposure_pct",
    "avg_win", "avg_loss", "total_fees", "total_slippage",
]


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(candles: Sequence, cfg: BacktestConfig) -> dict:
    """Backtest one config against a pre-converted candle list."""
    if not candles:
        return {}
    return Backtester(cfg).run(CandleFeed(list(candles))).metrics


def summarise(metrics: dict) -> dict:
    return {k: metrics.get(k) for k in SUMMARY_KEYS}


def objective_expectancy_pct(m: dict, min_trades: int, min_t: float = 0.0) -> float:
    """
    Rank by per-trade % edge, but disqualify samples too small to mean anything.

    Returning -inf rather than skipping keeps disqualified rows in the output so
    the reason a configuration lost is visible.

    ``min_t`` additionally disqualifies configurations whose edge is not
    statistically distinguishable from zero. Without it a 216-cell grid reliably
    surfaces a "winner" with t ≈ 0.8 that is pure sampling noise, which is
    exactly how a parameter search manufactures a strategy that dies out of
    sample.
    """
    if not m or (m.get("total_trades") or 0) < min_trades:
        return float("-inf")
    v = m.get("expectancy_pct")
    if v is None:
        return float("-inf")
    if min_t > 0:
        t = m.get("expectancy_t_stat")
        # One-sided on purpose. A significantly NEGATIVE edge is interesting
        # (see BacktestConfig.invert_signals) but must never be selectable here.
        if t is None or float(t) < min_t:
            return float("-inf")
    return float(v)


# ── Grid construction ─────────────────────────────────────────────────────────

def expand(grid: dict[str, Iterable[Any]]) -> list[dict]:
    """Cartesian product of a {param: values} mapping."""
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def geometry_grid(sl_values: Sequence[float], rr_values: Sequence[float]) -> list[dict]:
    """
    TP/SL geometry expressed as (stop distance, reward:risk).

    Parameterising by R:R rather than by an independent tp_pct keeps the grid on
    the axis that actually matters once costs are included: how large the stop is
    relative to the ~0.12% round-trip cost, and how much the target pays for it.
    """
    out = []
    for sl in sl_values:
        for rr in rr_values:
            out.append({"sl_pct": round(float(sl), 4), "tp_pct": round(float(sl) * rr, 4),
                        "_rr": rr})
    return out


def search(
    candles: Sequence,
    base_cfg: BacktestConfig,
    param_sets: Sequence[dict],
    min_trades: int,
    min_t: float = 0.0,
    objective: Callable[..., float] = objective_expectancy_pct,
    label: str = "",
) -> list[dict]:
    """Evaluate every param set on one span and return rows sorted best-first."""
    rows: list[dict] = []
    t0 = time.time()
    for i, params in enumerate(param_sets, 1):
        cfg_params = {k: v for k, v in params.items() if not k.startswith("_")}
        cfg = replace(base_cfg, **cfg_params)
        m = evaluate(candles, cfg)
        rows.append({
            "params": params,
            "score": objective(m, min_trades, min_t),
            **summarise(m),
        })
        if i % 50 == 0 or i == len(param_sets):
            print(f"    [{label}] {i}/{len(param_sets)} evaluated "
                  f"({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


# ── Reporting ─────────────────────────────────────────────────────────────────

_TABLE_COLS = [
    ("trades", "total_trades", 7, "d"),
    ("win%", "win_rate_pct", 7, ".2f"),
    ("exp%/tr", "expectancy_pct", 9, ".4f"),
    ("t", "expectancy_t_stat", 6, ".2f"),
    ("PF", "profit_factor", 6, ".3f"),
    ("ret%", "return_pct", 8, ".2f"),
    ("maxDD%", "max_drawdown_pct", 8, ".2f"),
    ("sharpe", "sharpe", 8, ".2f"),
    ("expo%", "exposure_pct", 7, ".1f"),
]


def _fmt(v: Any, width: int, spec: str) -> str:
    if v is None:
        return f"{'-':>{width}}"
    try:
        return f"{v:>{width}{spec}}"
    except (ValueError, TypeError):
        return f"{str(v):>{width}}"


def print_table(rows: Sequence[dict], top: int = 15, param_keys: Sequence[str] = ()) -> None:
    if not rows:
        print("  (no results)")
        return
    pk = list(param_keys) or [k for k in rows[0]["params"] if not k.startswith("_")]
    head = "  " + "".join(f"{k:>10}" for k in pk)
    head += "".join(f"{name:>{w}}" for name, _, w, _ in _TABLE_COLS)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for r in rows[:top]:
        line = "  " + "".join(f"{str(r['params'].get(k, '')):>10}" for k in pk)
        line += "".join(_fmt(r.get(key), w, spec) for _, key, w, spec in _TABLE_COLS)
        if r["score"] == float("-inf"):
            line += "  (below min_trades)"
        print(line)


def survival(train_rows: Sequence[dict], val_rows_by_key: dict, top_k: int) -> dict:
    """How many of the TRAIN top-K keep a positive edge on VALIDATION."""
    top = [r for r in train_rows[:top_k] if r["score"] != float("-inf")]
    survived = 0
    for r in top:
        v = val_rows_by_key.get(_key(r["params"]))
        if v and (v.get("expectancy_pct") or 0) > 0:
            survived += 1
    return {
        "top_k": len(top),
        "survived": survived,
        "survival_rate": round(survived / len(top), 3) if top else None,
    }


def _key(params: dict) -> tuple:
    return tuple(sorted((k, v) for k, v in params.items() if not k.startswith("_")))


# ── Stages ────────────────────────────────────────────────────────────────────

def stage(
    name: str,
    param_sets: Sequence[dict],
    train_c: Sequence, val_c: Sequence,
    base_cfg: BacktestConfig,
    min_trades: int,
    top_k: int,
    min_t: float = 0.0,
    param_keys: Sequence[str] = (),
) -> dict:
    """
    Fit on TRAIN, screen the top-K on VALIDATION, report both.

    VALIDATION is only ever run for candidates TRAIN already liked, so it stays
    a screen rather than a second fitting surface.
    """
    print(f"\n{'=' * 78}\nSTAGE: {name}  ({len(param_sets)} configurations)\n{'=' * 78}")
    print("  fitting on TRAIN...")
    train_rows = search(train_c, base_cfg, param_sets, min_trades, min_t,
                        label=f"{name}/train")

    cleared = [r for r in train_rows if r["score"] != float("-inf")]
    print(f"\n  {len(cleared)}/{len(train_rows)} configurations cleared the gates "
          f"(min_trades={min_trades}, t>={min_t})")
    if min_t > 0 and not cleared:
        print(f"  ! nothing cleared t >= {min_t}: no configuration in this grid has a "
              f"per-trade edge distinguishable from zero, so anything that looks "
              f"good below is sampling noise")

    print(f"\n  TRAIN — top {top_k} by expectancy per trade:")
    print_table(train_rows, top=top_k, param_keys=param_keys)

    shortlist = [r for r in train_rows[:top_k] if r["score"] != float("-inf")]
    print(f"\n  screening {len(shortlist)} candidate(s) on VALIDATION...")
    val_rows = search(
        val_c, base_cfg, [r["params"] for r in shortlist], min_trades, min_t,
        label=f"{name}/val",
    )
    val_by_key = {_key(r["params"]): r for r in val_rows}

    print(f"\n  VALIDATION — same candidates, unseen data:")
    print_table(
        sorted(val_rows, key=lambda r: r["score"], reverse=True),
        top=top_k, param_keys=param_keys,
    )

    surv = survival(train_rows, val_by_key, top_k)
    print(f"\n  survival: {surv['survived']}/{surv['top_k']} of the TRAIN top-K keep "
          f"a positive edge on VALIDATION (rate={surv['survival_rate']})")
    if surv["survival_rate"] is not None and surv["survival_rate"] < 0.5:
        print("  ! less than half survived — this grid is largely fitting noise")

    # Choose on VALIDATION among TRAIN-approved candidates, requiring both to agree.
    both_positive = [
        r for r in val_rows
        if r["score"] != float("-inf") and (r.get("expectancy_pct") or 0) > 0
    ]
    chosen = both_positive[0] if both_positive else None
    if chosen:
        print(f"\n  chosen: {chosen['params']}")
        print(f"          val expectancy_pct={chosen['expectancy_pct']} "
              f"t={chosen['expectancy_t_stat']} win%={chosen['win_rate_pct']} "
              f"trades={chosen['total_trades']}")
    else:
        print("\n  chosen: NONE — no configuration held a positive edge on VALIDATION")

    return {
        "name": name,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "survival": surv,
        "chosen": chosen,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--bars", type=int, default=20_000)
    ap.add_argument("--fee-pct", type=float, default=0.04)
    ap.add_argument("--slippage-pct", type=float, default=0.02)
    ap.add_argument("--min-trades", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--min-t", type=float, default=2.0,
                    help="minimum |t| on per-trade edge for a config to be "
                         "eligible; 0 disables the significance gate")
    ap.add_argument("--stage", default="all", choices=["geometry", "signal", "all"])
    ap.add_argument("--sl-pct", type=float, default=None,
                    help="fix the stop distance instead of searching it")
    ap.add_argument("--tp-pct", type=float, default=None,
                    help="fix the target distance instead of searching it")
    ap.add_argument("--invert", action="store_true",
                    help="trade the opposite of every signal")
    ap.add_argument("--tag", default="search")
    ap.add_argument("--min-tstat", type=float, default=2.0, dest="min_t",
                    help="minimum t-statistic on per-trade edge for a configuration "
                         "to be eligible at all; 0 disables the significance gate")
    args = ap.parse_args()

    df = load_binance(args.symbol, args.timeframe, args.bars, use_cache=True)
    n = len(df)
    i_train, i_val = int(n * 0.50), int(n * 0.75)
    train_df, val_df, test_df = df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:]

    print(f"data: {n} {args.timeframe} bars  {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    for nm, d in (("TRAIN", train_df), ("VALIDATION", val_df), ("TEST", test_df)):
        print(f"  {nm:11s} {len(d):6d} bars  {d.index[0]:%Y-%m-%d} .. {d.index[-1]:%Y-%m-%d}")
    print(f"costs: fee={args.fee_pct}%  slippage={args.slippage_pct}%  "
          f"round-trip ~{2 * (args.fee_pct + args.slippage_pct):.2f}% of notional")

    base = BacktestConfig(
        symbol=args.symbol, timeframe=args.timeframe,
        fee_pct=args.fee_pct, slippage_pct=args.slippage_pct,
        min_trades_for_significance=args.min_trades,
        invert_signals=args.invert,
    )
    if args.sl_pct is not None:
        base = replace(base, sl_pct=args.sl_pct)
    if args.tp_pct is not None:
        base = replace(base, tp_pct=args.tp_pct)
    print(f"base geometry: sl_pct={base.sl_pct} tp_pct={base.tp_pct} "
          f"(cost is {2 * (args.fee_pct + args.slippage_pct) / base.sl_pct * 100:.0f}% "
          f"of one risk unit)  invert={base.invert_signals}")
    train_c, val_c, test_c = (df_to_candles(d) for d in (train_df, val_df, test_df))

    stages: list[dict] = []
    best_cfg = base

    if args.stage in ("geometry", "all"):
        geo = geometry_grid(
            sl_values=[0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0],
            rr_values=[0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
        )
        st = stage("TP/SL geometry", geo, train_c, val_c, base,
                   args.min_trades, args.top_k, min_t=args.min_t,
                   param_keys=["sl_pct", "tp_pct", "_rr"])
        stages.append(st)
        if st["chosen"]:
            best_cfg = replace(
                best_cfg,
                sl_pct=st["chosen"]["params"]["sl_pct"],
                tp_pct=st["chosen"]["params"]["tp_pct"],
            )
            print(f"\n  carrying forward sl_pct={best_cfg.sl_pct} tp_pct={best_cfg.tp_pct}")

    if args.stage in ("signal", "all"):
        sig = expand({
            "smooth_period": [5, 10, 20],
            "peak_lookback": [7, 14, 28],
            "avg_period":    [3, 7, 14],
            "trend_period":  [20, 50, 100, 200],
            "use_ema":       [True, False],
        })
        st = stage("signal parameters", sig, train_c, val_c, best_cfg,
                   args.min_trades, args.top_k, min_t=args.min_t,
                   param_keys=["smooth_period", "peak_lookback", "avg_period",
                               "trend_period", "use_ema"])
        stages.append(st)
        if st["chosen"]:
            best_cfg = replace(best_cfg, **{
                k: v for k, v in st["chosen"]["params"].items() if not k.startswith("_")
            })

    # ── TEST: touched once, for the final configuration only ──────────────────
    print(f"\n{'=' * 78}\nFINAL — TEST span, evaluated once\n{'=' * 78}")
    print(f"  config: sl_pct={best_cfg.sl_pct} tp_pct={best_cfg.tp_pct} "
          f"smooth={best_cfg.smooth_period} peak={best_cfg.peak_lookback} "
          f"avg={best_cfg.avg_period} trend={best_cfg.trend_period} "
          f"use_ema={best_cfg.use_ema}")
    any_chosen = any(s["chosen"] for s in stages)
    if not any_chosen:
        print("  no configuration survived VALIDATION, so TEST is reported for the "
              "unchanged defaults only — there is nothing to promote.")

    final = {}
    for nm, cs in (("TRAIN", train_c), ("VALIDATION", val_c), ("TEST", test_c)):
        m = evaluate(cs, best_cfg)
        final[nm] = m
        print(f"\n  {nm}")
        for k in ("total_trades", "win_rate_pct", "expectancy_pct", "expectancy_t_stat",
                  "profit_factor", "return_pct", "max_drawdown_pct", "sharpe", "sortino",
                  "exposure_pct", "sample_is_significant"):
            print(f"    {k:24s} {m.get(k)}")
        bh = (m.get("benchmark") or {}).get("return_pct")
        print(f"    {'buy&hold return_pct':24s} {bh}")
        print(f"    {'beats_buy_and_hold':24s} {m.get('beats_buy_and_hold')}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.tag}_{args.symbol}_{args.timeframe}_{args.bars}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "data": {"bars": n, "first": str(df.index[0]), "last": str(df.index[-1])},
            "base_config": asdict(base),
            "final_config": asdict(best_cfg),
            "stages": [
                {"name": s["name"], "survival": s["survival"], "chosen": s["chosen"],
                 "train_rows": s["train_rows"], "val_rows": s["val_rows"]}
                for s in stages
            ],
            "final": final,
        }, f, indent=2, default=str)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
