"""
Triple-barrier labelling: what the bars actually did, not what a model assumes.

Every measured number in this project comes from here. A signal is not a
prediction of a return, it is a claim that price will touch one level before
another, so the only honest way to score it is to walk the real highs and lows
forward from the fill and record which barrier was touched first.

The rules encoded below mirror :meth:`agents.paper_trader.PaperTrader.replay`
exactly, because a research number that uses different rules from the executor is
not a research number:

* A signal on bar ``i`` is filled at the **open of bar ``i + 1``**. Nothing at or
  after the fill bar informs the decision.
* The scan starts on the fill bar itself — a bar can and does reach both of its
  own barriers.
* **A bar containing both barriers counts as a stop.** Bar data cannot say which
  came first, and assuming the target is the single most effective way to
  manufacture a fake edge. This choice biases every measured hit rate *down*.
* An optional time limit closes the trade at that bar's close, in whatever state
  it is. Without one, a wide stop hides losses in open positions indefinitely.
* Trades do not overlap by default. Overlapping trades share bars, which
  correlates their outcomes and inflates every t-statistic computed from them —
  the sample would look several times larger than the information it contains.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .barriers import log_barriers, p_target_first
from .costs import CostModel
from .stats import (bootstrap_ci, deflated_t, expected_max_t, required_samples,
                    t_stat, wilson_interval)

TP, SL, TIMEOUT = 1, -1, 0
_OUTCOME_NAME = {TP: "TP", SL: "SL", TIMEOUT: "TIME"}


def ohlc(df) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(open, high, low, close)`` as float arrays, accepting either casing."""
    def col(name: str) -> np.ndarray:
        for key in (name, name.capitalize(), name.upper()):
            if key in df:
                return np.asarray(df[key], dtype=float)
        raise KeyError(f"frame has no {name!r} column")
    return col("open"), col("high"), col("low"), col("close")


@dataclass(frozen=True)
class Event:
    """A signal to be labelled: bar index, direction and the two barriers."""

    signal_idx: int
    side: str
    sl: float
    tp: float

    @property
    def dir(self) -> int:
        return 1 if self.side.upper() == "BUY" else -1


@dataclass(frozen=True)
class Trade:
    """One labelled round trip, in risk units."""

    signal_idx: int
    entry_idx: int
    exit_idx: int
    side: str
    entry: float
    sl: float
    tp: float
    exit_price: float
    outcome: int
    bars_held: int
    rr: float
    r_gross: float
    cost_r: float

    @property
    def r_net(self) -> float:
        return self.r_gross - self.cost_r

    @property
    def won(self) -> bool:
        return self.outcome == TP

    def describe(self) -> str:
        return (f"#{self.signal_idx} {self.side} {self.entry:.2f} "
                f"-> {_OUTCOME_NAME[self.outcome]} {self.exit_price:.2f} "
                f"({self.bars_held} bars, {self.r_net:+.2f}R)")


# ══════════════════════════════════════════════════════════════════════════════
# The walk
# ══════════════════════════════════════════════════════════════════════════════

def walk_barriers(high, low, close, start: int, sl: float, tp: float,
                  side: str = "BUY", max_bars: int = 0
                  ) -> tuple[int, int, float]:
    """
    First barrier touched from bar ``start`` onward: ``(outcome, idx, price)``.

    ``max_bars = 0`` means no time limit; the walk then runs to the end of the
    data and returns :data:`TIMEOUT` at the last bar if neither level is reached.
    """
    h, l, c = (np.asarray(x, dtype=float) for x in (high, low, close))
    n = c.size
    if start >= n:
        raise IndexError(f"start={start} is past the end of {n} bars")
    long = side.upper() == "BUY"
    stop = n - 1 if max_bars <= 0 else min(n - 1, start + max_bars - 1)
    for i in range(start, stop + 1):
        hit_tp = h[i] >= tp if long else l[i] <= tp
        hit_sl = l[i] <= sl if long else h[i] >= sl
        if hit_sl:                      # both in one bar → stop, see module note
            return SL, i, sl
        if hit_tp:
            return TP, i, tp
    return TIMEOUT, stop, float(c[stop])


def label_events(df, events: Iterable[Event | Sequence], *,
                 cost: CostModel | None = None, max_bars: int = 0,
                 bar_hours: float = 0.0, allow_overlap: bool = False
                 ) -> list[Trade]:
    """
    Label a stream of signals against real bars. Returns trades in time order.

    ``events`` may hold :class:`Event` instances or plain
    ``(signal_idx, side, sl, tp)`` tuples. Signals whose fill bar does not exist,
    or whose barriers sit on the wrong side of the fill, are dropped rather than
    silently mislabelled — a target below the entry on a long is a bug upstream.
    """
    o, h, l, c = ohlc(df)
    n = c.size
    model = cost or CostModel()
    evs = [e if isinstance(e, Event) else Event(*e) for e in events]
    evs.sort(key=lambda e: e.signal_idx)

    trades: list[Trade] = []
    free_from = -1
    for ev in evs:
        entry_idx = ev.signal_idx + 1
        if entry_idx >= n or ev.signal_idx < 0:
            continue
        if not allow_overlap and ev.signal_idx < free_from:
            continue
        entry = float(o[entry_idx])
        risk = abs(entry - ev.sl)
        reward = abs(ev.tp - entry)
        if risk <= 0 or reward <= 0:
            continue
        if ev.dir > 0 and not (ev.sl < entry < ev.tp):
            continue
        if ev.dir < 0 and not (ev.tp < entry < ev.sl):
            continue

        outcome, exit_idx, exit_price = walk_barriers(
            h, l, c, entry_idx, ev.sl, ev.tp, ev.side, max_bars)
        rr = reward / risk
        if outcome == TP:
            r_gross = rr
        elif outcome == SL:
            r_gross = -1.0
        else:
            r_gross = (exit_price - entry) * ev.dir / risk
        bars_held = exit_idx - entry_idx + 1
        cost_r = model.in_risk_units(risk / entry * 100.0,
                                     bars_held * bar_hours, ev.side)
        trades.append(Trade(ev.signal_idx, entry_idx, exit_idx, ev.side.upper(),
                            entry, ev.sl, ev.tp, exit_price, outcome, bars_held,
                            rr, r_gross, cost_r))
        free_from = exit_idx
    return trades


# ══════════════════════════════════════════════════════════════════════════════
# Scoring
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class EdgeStats:
    """
    Everything needed to accept or reject a measured edge, and nothing else.

    ``hit_rate`` counts targets over *all* trades, so a time-stopped trade is not
    a win; ``timeout_share`` is reported separately because a large one means the
    two-barrier arithmetic below is only an approximation of the real payoff.
    ``baseline`` is the driftless coin flip for the average geometry actually
    traded — the number ``hit_rate`` has to beat before anything else is
    discussed.
    """

    n: int
    wins: int
    stops: int
    timeouts: int
    hit_rate: float
    mean_rr: float
    baseline: float
    edge_pp: float
    ci_lo: float
    ci_hi: float
    mean_r: float
    boot_lo: float
    boot_hi: float
    mean_cost_r: float
    t: float
    t_ceiling: float
    t_deflated: float
    required_n: int
    mean_bars: float

    @property
    def timeout_share(self) -> float:
        return self.timeouts / self.n if self.n else 0.0

    @property
    def significant(self) -> bool:
        """Positive expectancy whose bootstrap interval excludes zero."""
        return self.n >= 30 and self.mean_r > 0.0 and self.boot_lo > 0.0

    @property
    def survives_search(self) -> bool:
        return self.t_deflated > 0.0

    @property
    def barrier_pure(self) -> bool:
        """Few enough time exits that the two-barrier arithmetic still applies."""
        return self.timeout_share <= 0.25

    @property
    def verdict(self) -> str:
        """
        One phrase, and it is allowed to say "no".

        A large time-exit share earns its own verdict rather than being folded
        into "EDGE": when most trades are closed by the clock, the profit comes
        from where price happened to be at bar N, not from the bracket that was
        sized and risk-managed. Reported as an edge it would be a claim about a
        strategy nobody is running.
        """
        if self.n < 30:
            return f"UNDECIDED ({self.n} trades, need {self.required_n})"
        if not self.significant:
            return "NO EDGE"
        if not self.barrier_pure:
            return (f"TIME-EXIT DRIVEN ({self.timeout_share * 100:.0f}% closed "
                    "by the clock, not by a barrier)")
        return "EDGE" if self.survives_search else "EDGE (not search-adjusted)"

    def lines(self) -> list[str]:
        return [
            f"trades          {self.n}  ({self.wins} TP / {self.stops} SL / "
            f"{self.timeouts} time, {self.mean_bars:.1f} bars avg)",
            f"hit rate        {self.hit_rate * 100:.2f}%   "
            f"95% CI [{self.ci_lo * 100:.2f}%, {self.ci_hi * 100:.2f}%]"
            + (f"   [{self.timeout_share * 100:.0f}% time exits]"
               if not self.barrier_pure else ""),
            f"baseline        {self.baseline * 100:.2f}%   "
            f"-> edge {self.edge_pp:+.2f}pp   (own log barriers, "
            f"{self.mean_rr:.2f}:1 in price)",
            f"cost            {self.mean_cost_r:.3f}R per trade",
            f"expectancy      {self.mean_r:+.4f}R   "
            f"boot 95% CI [{self.boot_lo:+.4f}, {self.boot_hi:+.4f}]",
            f"t-stat          {self.t:+.2f}   vs search ceiling "
            f"{self.t_ceiling:.2f}   -> deflated {self.t_deflated:+.2f}",
            f"n for detection {self.required_n}",
            f"verdict         {self.verdict}",
        ]


_EMPTY = EdgeStats(0, 0, 0, 0, float("nan"), float("nan"), float("nan"),
                   float("nan"), 0.0, 1.0, float("nan"), float("nan"),
                   float("nan"), float("nan"), 0.0, 0.0, 0.0, -1, float("nan"))


def mean_baseline(trades: Sequence[Trade]) -> float:
    """
    Driftless hit rate the trades' own geometry hands out for free.

    Averaged over each trade's *log* barrier distances rather than derived from
    the mean price-space reward-to-risk, because that is the space the
    first-passage probability lives in. The two disagree by more than they look:
    a 2.87% target against a 3.83% stop is 0.749:1 in price and pays a driftless
    57.99%, where ``1 / (1 + 0.749)`` claims 57.18%. Understating the baseline by
    0.8pp overstates every measured edge by the same amount, in the flattering
    direction, and it made this function disagree with
    :func:`quant.plan.plan_trade` about the same bracket.

    The asymmetry is real, not an artefact: at equal percentages a long's target
    is the shorter log distance, so a long is handed 57.99% and a short 56.34%.
    Mixed samples land in between, which is why this is a mean over trades and
    not a formula applied to one ratio.
    """
    ps: list[float] = []
    for t in trades:
        try:
            a, b = log_barriers(t.entry, t.sl, t.tp, t.side)
        except ValueError:
            continue                    # degenerate geometry, nothing to score
        ps.append(p_target_first(a, b))
    return float(np.mean(ps)) if ps else float("nan")


def summarise(trades: Sequence[Trade], n_trials: int = 1,
              confidence: float = 0.95) -> EdgeStats:
    """
    Score a set of labelled trades.

    ``n_trials`` is how many configurations were searched to arrive at this one.
    Pass the real number — the size of the parameter grid, not 1 — or the
    deflated t is meaningless. Selecting the best of a 56-cell grid and reporting
    ``n_trials=1`` is precisely the error :func:`quant.stats.expected_max_t`
    exists to catch.
    """
    if not trades:
        return _EMPTY
    n = len(trades)
    r_net = np.array([t.r_net for t in trades], dtype=float)
    wins = sum(1 for t in trades if t.outcome == TP)
    stops = sum(1 for t in trades if t.outcome == SL)
    timeouts = n - wins - stops
    mean_rr = float(np.mean([t.rr for t in trades]))
    base = mean_baseline(trades)
    hit = wins / n
    lo, hi = wilson_interval(wins, n, confidence)
    blo, bhi = bootstrap_ci(r_net, confidence)
    ceiling = expected_max_t(n_trials)
    need = required_samples(hit, base) if 0 < hit < 1 and 0 < base < 1 else -1
    return EdgeStats(
        n=n, wins=wins, stops=stops, timeouts=timeouts, hit_rate=hit,
        mean_rr=mean_rr, baseline=base, edge_pp=(hit - base) * 100.0,
        ci_lo=lo, ci_hi=hi, mean_r=float(r_net.mean()), boot_lo=blo, boot_hi=bhi,
        mean_cost_r=float(np.mean([t.cost_r for t in trades])),
        t=t_stat(r_net), t_ceiling=ceiling,
        t_deflated=deflated_t(t_stat(r_net), n_trials), required_n=need,
        mean_bars=float(np.mean([t.bars_held for t in trades])),
    )
