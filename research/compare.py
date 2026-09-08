"""
Strategy comparison under one honest protocol.

Objective: **maximise win rate, subject to gates that make a high win rate mean
something.** A configuration is only eligible if, on TRAIN:

  * ``total_trades >= min_trades``      (default 40)
  * ``expectancy_pct > 0``              it makes money per trade after costs
  * ``expectancy_t_stat >= min_t``      (default 2.0) the edge is distinguishable
                                        from zero at this sample size

Without those gates "highest win rate" is trivially won by a wide stop and a
narrow target. Measured on this repo's own data: moving from ``sl=0.25/tp=0.60``
to ``sl=0.80/tp=0.60`` lifted win rate from 25.7% to 52.7% while expectancy went
from -0.129% to -0.136% per trade. Twice the win rate, slightly worse strategy.

Protocol:
  TRAIN       50%   grid searched here, and only here
  VALIDATION  25%   the TRAIN shortlist is re-checked here under the same gates
  TEST        25%   the single surviving configuration per strategy, once

Anything that fails VALIDATION is reported as failed and never promoted, however
good TRAIN looked.

Usage:
    python -m research.compare --bars 20000
    python -m research.compare --strategies bb_fade,rsi2_pullback --min-tstat 2
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from backtest.config import BacktestConfig
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.data.loader import load_binance
from backtest.engine.backtester import Backtester
from backtest.strategy import available, build_strategy

RESULTS_DIR = Path(__file__).parent / "results"

REPORT_KEYS = [
    "total_trades", "win_rate_pct", "expectancy_pct", "expectancy_t_stat",
    "profit_factor", "payoff_ratio", "return_pct", "max_drawdown_pct",
    "sharpe", "sortino", "exposure_pct", "avg_win", "avg_loss",
    "total_fees", "total_slippage", "sample_days", "sample_is_significant",
]


# ── Grid ──────────────────────────────────────────────────────────────────────

def geometry_grid(
    sl_values: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    rr_values: Sequence[float] = (0.5, 0.75, 1.0, 1.5, 2.0),
    hold_values: Sequence[int] = (0, 8, 24, 96),
) -> list[dict]:
    """
    Deliberately coarse: 80 cells, not thousands.

    A fine grid over many axes finds a winner by chance — the earlier 216-cell
    signal-parameter search produced 28 "positive" cells with t between 0.30 and
    0.83, none of which survived. Fewer, wider-spaced cells make a survivor more
    likely to be real.

    ``rr < 1`` (target closer than the stop) is included precisely because that
    is the high-win-rate corner, so the gates get tested against it rather than
    the corner being quietly excluded.
    """
    out = []
    for sl in sl_values:
        for rr in rr_values:
            for hold in hold_values:
                out.append({
                    "sl_pct": round(float(sl), 4),
                    "tp_pct": round(float(sl) * rr, 4),
                    "max_holding_bars": int(hold),
                    "_rr": rr,
                })
    return out


def stops_from_volatility(df: pd.DataFrame, atr_length: int = 14,
                          multiples: Sequence[float] = (0.5, 1.0, 2.0, 3.0)
                          ) -> tuple[list[float], float]:
    """
    Derive the stop grid from the data's own median ATR%, as multiples of it.

    A fixed percentage grid is meaningless across timeframes: 1% is a wide stop
    on 15m bars and a tight one on 4h bars. Anchoring to median ATR% keeps "1x
    ATR" comparable everywhere, which is what makes a 15m-vs-4h comparison a
    comparison rather than two unrelated experiments.

    Returns ``(sl_values, median_atr_pct)``.
    """
    from backtest.strategy import features as F

    ap = F.atr_pct(df["high"].to_numpy(dtype=float),
                   df["low"].to_numpy(dtype=float),
                   df["close"].to_numpy(dtype=float), atr_length)
    med = float(pd.Series(ap).median())
    if not (med > 0):
        return list(( 0.5, 1.0, 1.5, 2.0)), 0.0
    return [round(med * m, 4) for m in multiples], med


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(candles, base_cfg: BacktestConfig, strategy_name: str, params: dict) -> dict:
    cfg_params = {k: v for k, v in params.items() if not k.startswith("_")}
    cfg = replace(base_cfg, **cfg_params)
    strat = build_strategy(strategy_name)
    return Backtester(cfg, strategy=strat).run(CandleFeed(list(candles))).metrics


def eligible(m: dict, min_trades: int, min_t: float) -> tuple[bool, str]:
    """Gates, with the reason returned so a rejection is never mysterious."""
    if not m:
        return False, "no result"
    n = m.get("total_trades") or 0
    if n < min_trades:
        return False, f"only {n} trades (<{min_trades})"
    e = m.get("expectancy_pct")
    if e is None or e <= 0:
        return False, f"expectancy {e} not positive"
    t = m.get("expectancy_t_stat")
    if t is None or t < min_t:
        return False, f"t={t} below {min_t}"
    return True, "ok"


def score(m: dict) -> float:
    """Win rate is the objective; eligibility is enforced separately."""
    return float(m.get("win_rate_pct") or 0.0)


# ── Reporting ─────────────────────────────────────────────────────────────────

_COLS = [
    ("sl%", "sl_pct", 7), ("tp%", "tp_pct", 7), ("rr", "_rr", 6), ("hold", "max_holding_bars", 6),
]
_MCOLS = [
    ("trades", "total_trades", 8, ".0f"),
    ("win%", "win_rate_pct", 8, ".2f"),
    ("exp%/tr", "expectancy_pct", 9, ".4f"),
    ("t", "expectancy_t_stat", 7, ".2f"),
    ("PF", "profit_factor", 7, ".3f"),
    ("ret%", "return_pct", 9, ".2f"),
    ("maxDD%", "max_drawdown_pct", 8, ".2f"),
    ("expo%", "exposure_pct", 7, ".1f"),
]


def _f(v: Any, w: int, spec: str = "") -> str:
    if v is None:
        return f"{'-':>{w}}"
    if not spec:
        return f"{str(v):>{w}}"
    try:
        return f"{float(v):>{w}{spec}}"
    except (TypeError, ValueError):
        return f"{str(v):>{w}}"


def print_rows(rows: Sequence[dict], top: int = 10) -> None:
    if not rows:
        print("      (none)")
        return
    head = "      " + "".join(f"{n:>{w}}" for n, _, w in _COLS)
    head += "".join(f"{n:>{w}}" for n, _, w, _ in _MCOLS)
    print(head)
    print("      " + "-" * (len(head) - 6))
    for r in rows[:top]:
        line = "      " + "".join(_f(r["params"].get(k), w) for _, k, w in _COLS)
        line += "".join(_f(r["metrics"].get(k), w, s) for _, k, w, s in _MCOLS)
        if not r["eligible"]:
            line += f"   x {r['reason']}"
        print(line)


def print_block(title: str, m: dict) -> None:
    print(f"\n    {title}")
    for k in REPORT_KEYS:
        print(f"      {k:24s} {m.get(k)}")
    b = m.get("benchmark") or {}
    print(f"      {'buy&hold return_pct':24s} {b.get('return_pct')}")
    print(f"      {'beats_buy_and_hold':24s} {m.get('beats_buy_and_hold')}")
    for note in m.get("notes", []):
        print(f"      ! {note}")


# ── One strategy end to end ───────────────────────────────────────────────────

def run_strategy(
    name: str,
    train_c, val_c, test_c,
    base_cfg: BacktestConfig,
    grid: Sequence[dict],
    min_trades: int,
    min_t: float,
    top_k: int,
) -> dict:
    print(f"\n{'=' * 92}\nSTRATEGY: {name}   ({len(grid)} configurations)\n{'=' * 92}")
    t0 = time.time()

    train_rows = []
    for i, params in enumerate(grid, 1):
        m = evaluate(train_c, base_cfg, name, params)
        ok, reason = eligible(m, min_trades, min_t)
        train_rows.append({"params": params, "metrics": m,
                           "eligible": ok, "reason": reason, "score": score(m)})
        if i % 20 == 0 or i == len(grid):
            print(f"    train {i}/{len(grid)} ({time.time() - t0:.0f}s)", flush=True)

    passed = sorted([r for r in train_rows if r["eligible"]],
                    key=lambda r: r["score"], reverse=True)
    print(f"\n    TRAIN: {len(passed)}/{len(train_rows)} configurations passed the gates "
          f"(trades>={min_trades}, expectancy>0, t>={min_t})")

    if not passed:
        print("    highest win rate among INELIGIBLE configurations, for context:")
        print_rows(sorted(train_rows, key=lambda r: r["score"], reverse=True), top=5)
        print("\n    -> nothing to screen. This strategy has no configuration with a "
              "demonstrable edge on TRAIN.")
        return {"strategy": name, "train_passed": 0, "promoted": None,
                "train_rows": train_rows, "val_rows": [], "final": {}}

    print("    TRAIN survivors, best win rate first:")
    print_rows(passed, top=top_k)

    shortlist = passed[:top_k]
    print(f"\n    screening {len(shortlist)} candidate(s) on VALIDATION...")
    val_rows = []
    for r in shortlist:
        m = evaluate(val_c, base_cfg, name, r["params"])
        ok, reason = eligible(m, min_trades, min_t)
        val_rows.append({"params": r["params"], "metrics": m,
                         "eligible": ok, "reason": reason, "score": score(m)})
    val_rows.sort(key=lambda r: r["score"], reverse=True)
    print("    VALIDATION:")
    print_rows(val_rows, top=top_k)

    survivors = [r for r in val_rows if r["eligible"]]
    rate = len(survivors) / len(val_rows) if val_rows else 0.0
    print(f"\n    survival: {len(survivors)}/{len(val_rows)} held up out of sample "
          f"(rate={rate:.2f})")
    if val_rows and rate < 0.5:
        print("    ! under half survived — treat any winner here as fragile")

    if not survivors:
        print("    -> REJECTED: nothing survived VALIDATION. Not promoted.")
        return {"strategy": name, "train_passed": len(passed), "promoted": None,
                "train_rows": train_rows, "val_rows": val_rows, "final": {}}

    chosen = survivors[0]
    print(f"\n    promoted: {chosen['params']}")
    final = {}
    for label, cs in (("TRAIN", train_c), ("VALIDATION", val_c), ("TEST", test_c)):
        m = evaluate(cs, base_cfg, name, chosen["params"])
        final[label] = m
        print_block(label, m)

    test_ok, test_reason = eligible(final["TEST"], min_trades, min_t)
    print(f"\n    TEST verdict: {'HOLDS' if test_ok else 'FAILS'} ({test_reason})")
    return {"strategy": name, "train_passed": len(passed), "promoted": chosen["params"],
            "train_rows": train_rows, "val_rows": val_rows, "final": final,
            "test_holds": test_ok, "test_reason": test_reason}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--bars", type=int, default=20_000)
    ap.add_argument("--fee-pct", type=float, default=0.04)
    ap.add_argument("--slippage-pct", type=float, default=0.02)
    ap.add_argument("--strategies", default=",".join(available()))
    ap.add_argument("--min-trades", type=int, default=40)
    ap.add_argument("--min-tstat", type=float, default=2.0, dest="min_t")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--sl-values", default="",
                    help="comma-separated stop percentages; default derives them "
                         "from the data's median ATR%% so the grid is comparable "
                         "across timeframes")
    ap.add_argument("--tag", default="compare")
    args = ap.parse_args()

    df = load_binance(args.symbol, args.timeframe, args.bars, use_cache=True)
    n = len(df)
    i_tr, i_va = int(n * 0.50), int(n * 0.75)
    train_df, val_df, test_df = df.iloc[:i_tr], df.iloc[i_tr:i_va], df.iloc[i_va:]

    print(f"data: {n} {args.timeframe} bars  {df.index[0]:%Y-%m-%d} .. {df.index[-1]:%Y-%m-%d}")
    for nm, d in (("TRAIN", train_df), ("VALIDATION", val_df), ("TEST", test_df)):
        print(f"  {nm:11s} {len(d):6d} bars  {d.index[0]:%Y-%m-%d} .. {d.index[-1]:%Y-%m-%d}")
    rt = 2 * (args.fee_pct + args.slippage_pct)
    print(f"costs: round trip ~{rt:.2f}% of notional")
    print(f"objective: highest win rate among configurations with trades>="
          f"{args.min_trades}, expectancy>0, t>={args.min_t}")

    base = BacktestConfig(
        symbol=args.symbol, timeframe=args.timeframe,
        fee_pct=args.fee_pct, slippage_pct=args.slippage_pct,
        min_trades_for_significance=args.min_trades,
    )
    train_c, val_c, test_c = (df_to_candles(d) for d in (train_df, val_df, test_df))

    if args.sl_values:
        sl_values = [float(x) for x in args.sl_values.split(",") if x.strip()]
        med = 0.0
    else:
        sl_values, med = stops_from_volatility(train_df)
    print(f"median ATR(14) on TRAIN: {med:.3f}% of price"
          if med else "stop grid supplied explicitly")
    print(f"stop grid: {sl_values}  (cost is "
          f"{rt / max(min(sl_values), 1e-9) * 100:.0f}% of the tightest risk unit, "
          f"{rt / max(max(sl_values), 1e-9) * 100:.0f}% of the widest)")
    grid = geometry_grid(sl_values=sl_values)

    names = [s.strip() for s in args.strategies.split(",") if s.strip()]
    results = [
        run_strategy(nm, train_c, val_c, test_c, base, grid,
                     args.min_trades, args.min_t, args.top_k)
        for nm in names
    ]

    # ── Leaderboard ───────────────────────────────────────────────────────────
    print(f"\n{'=' * 92}\nLEADERBOARD — TEST span, promoted configurations only\n{'=' * 92}")
    hdr = (f"{'strategy':18}{'promoted':>9}{'trades':>8}{'win%':>8}{'exp%/tr':>10}"
           f"{'t':>7}{'PF':>7}{'ret%':>9}{'maxDD%':>9}{'vs B&H':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if not r["promoted"]:
            print(f"{r['strategy']:18}{'no':>9}"
                  f"{'-':>8}{'-':>8}{'-':>10}{'-':>7}{'-':>7}{'-':>9}{'-':>9}{'-':>9}"
                  "   rejected before TEST")
            continue
        m = r["final"]["TEST"]
        bh = (m.get("benchmark") or {}).get("return_pct")
        beats = m.get("beats_buy_and_hold")
        print(f"{r['strategy']:18}{'yes':>9}"
              f"{_f(m.get('total_trades'), 8, '.0f')}{_f(m.get('win_rate_pct'), 8, '.2f')}"
              f"{_f(m.get('expectancy_pct'), 10, '.4f')}{_f(m.get('expectancy_t_stat'), 7, '.2f')}"
              f"{_f(m.get('profit_factor'), 7, '.3f')}{_f(m.get('return_pct'), 9, '.2f')}"
              f"{_f(m.get('max_drawdown_pct'), 9, '.2f')}"
              f"{('yes' if beats else 'no'):>9}   (B&H {bh}%)")

    held = [r for r in results if r.get("test_holds")]
    print()
    if held:
        best = max(held, key=lambda r: r["final"]["TEST"]["win_rate_pct"])
        print(f"highest win rate that survived TRAIN, VALIDATION and TEST: "
              f"{best['strategy']} at {best['final']['TEST']['win_rate_pct']}% "
              f"({best['final']['TEST']['total_trades']} trades, "
              f"expectancy {best['final']['TEST']['expectancy_pct']}%/trade)")
    else:
        print("no strategy cleared all three spans. Nothing is being promoted, and no "
              "win-rate figure from this run should be quoted as an improvement.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.tag}_{args.symbol}_{args.timeframe}_{args.bars}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "data": {"bars": n, "first": str(df.index[0]), "last": str(df.index[-1])},
            "base_config": asdict(base),
            "gates": {"min_trades": args.min_trades, "min_tstat": args.min_t},
            "results": results,
        }, f, indent=2, default=str)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
