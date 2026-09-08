"""
The live gate: the same measurement the research CLI runs, applied before a fill.

A backtest that scores a strategy and a live loop that trades it are only
comparable if both compute their numbers the same way. Until this module existed
the live loop had no numbers at all: it took every signal the strategy emitted,
hung the configured percent bracket on the fill, and sent it. Whether that
bracket's hit rate had ever been measured -- let alone whether it cleared the
breakeven implied by its own reward-to-risk and the fee schedule -- was not a
question the code was able to ask.

This module asks it, on real bars, at the moment of the decision:

1. label the strategy's own history over the frame it is trading
   (:func:`quant.labeling.label_events`, next-open fills, both-barriers-is-a-stop),
2. summarise it into a hit rate with a Wilson lower bound
   (:func:`quant.labeling.summarise`),
3. price the pending trade against that measurement
   (:func:`quant.plan.plan_trade`),
4. return TAKE or SKIP with the arithmetic attached.

Two deliberate properties:

* **The default answer is no.** ``require_edge=True`` refuses any trade whose
  measured lower bound does not clear breakeven. A system that trades while the
  question is open is a system betting that the answer is yes.
* **The search is charged for.** Geometry chosen by grid search gets its
  t-statistic deflated by :func:`quant.stats.expected_max_t`; a configuration
  that only looks good because many were tried is refused with that as the
  stated reason.

Labelling a multi-thousand-bar frame costs real time, so :class:`LiveGate`
caches the measurement per (last bar, geometry) and recomputes only when a new
bar closes. Dependency direction is preserved: this module knows nothing about
the strategy registry, the exchange or ``config`` -- callers hand it a frame and
a list of signal-shaped objects.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

import numpy as np

from .costs import CostModel
from .labeling import EdgeStats, Event, label_events, ohlc, summarise
from .plan import RiskLimits, TradePlan, plan_trade, sigma_barriers
from .vol import yang_zhang_sigma

BAR_HOURS: dict[str, float] = {
    "1m": 1 / 60, "3m": 0.05, "5m": 5 / 60, "15m": 0.25, "30m": 0.5,
    "1h": 1.0, "2h": 2.0, "4h": 4.0, "6h": 6.0, "12h": 12.0, "1d": 24.0,
}


def bar_hours(timeframe: str) -> float:
    """Hours per bar, 0.0 for an unknown timeframe (which disables funding)."""
    return BAR_HOURS.get(timeframe, 0.0)


@dataclass(frozen=True)
class Geometry:
    """How barriers are placed. The thing a grid search searches over."""

    mode: str = "sigma"            # "sigma" or "fixed"
    sl_sigma: float = 1.5          # sigma mode: stop distance in sigmas
    rr: float = 1.5                # target as a multiple of the stop distance
    sl_pct: float = 3.83           # fixed mode: stop distance in percent
    tp_pct: float = 0.0            # fixed mode: explicit target percent, or 0
    sigma_length: int = 20
    max_bars: int = 0              # time stop in bars, 0 for none

    def key(self) -> tuple:
        return (self.mode, self.sl_sigma, self.rr, self.sl_pct, self.tp_pct,
                self.sigma_length, self.max_bars)

    @property
    def target_pct(self) -> float:
        """Fixed mode: the target distance, ``sl_pct * rr`` unless one is given.

        An explicit ``tp_pct`` is how the legacy bracket is reproduced exactly.
        Deriving the target from ``rr`` alone silently replaced a configured
        2.87% target with 5.75% and reported the result as the same geometry.
        """
        return self.tp_pct if self.tp_pct > 0 else self.sl_pct * self.rr

    @property
    def ratio(self) -> float:
        """Reward-to-risk this geometry requests, in whichever mode it is in."""
        if self.mode == "fixed":
            return self.target_pct / self.sl_pct if self.sl_pct > 0 else 0.0
        return self.rr

    def describe(self) -> str:
        stop = (f"{self.sl_sigma:g} sigma" if self.mode == "sigma"
                else f"{self.sl_pct:g}%")
        clock = f", {self.max_bars} bar time stop" if self.max_bars else ""
        return f"{stop} stop at {self.ratio:.3g}:1{clock}"


def sigma_series(df, length: int = 20) -> np.ndarray:
    """Per-bar Yang-Zhang sigma of log price for the frame."""
    o, h, l, c = ohlc(df)
    return yang_zhang_sigma(o, h, l, c, length)


def signal_events(df, signals: Iterable[Any], *, geom: Geometry,
                  sigma: np.ndarray | None = None) -> list[Event]:
    """
    Turn signal-shaped objects into labellable barrier events.

    A signal need only expose ``signal_ts`` (a unix second matching a bar in the
    frame's index), ``action``, and optionally ``sl_pct``/``tp_pct`` overrides
    used in fixed mode. Barriers are computed from the *next* bar's open, which
    is where the trade would actually fill, so nothing at or after the fill
    informs the levels.
    """
    o = np.asarray(df["open"] if "open" in df else df["Open"], dtype=float)
    n = len(df)
    if geom.mode == "sigma" and sigma is None:
        sigma = sigma_series(df, geom.sigma_length)
    pos = {int(t.timestamp()): i for i, t in enumerate(df.index)}
    out: list[Event] = []
    for s in signals:
        ts = getattr(s, "signal_ts", None)
        if ts is None:
            continue
        i = pos.get(int(ts))
        if i is None or i + 1 >= n:
            continue
        side = str(getattr(s, "action", "")).upper()
        if side not in ("BUY", "SELL"):
            continue
        entry = float(o[i + 1])
        if geom.mode == "sigma":
            sg = float(sigma[i])
            if not np.isfinite(sg) or sg <= 0:
                continue
            sl, tp = sigma_barriers(entry, sg, side, sl_sigma=geom.sl_sigma,
                                    rr=geom.rr)
        else:
            stop = float(getattr(s, "sl_pct", 0) or geom.sl_pct)
            take = float(getattr(s, "tp_pct", 0) or 0.0)
            if take <= 0:
                take = (geom.target_pct if stop == geom.sl_pct
                        else stop * geom.ratio)
            if side == "BUY":
                sl, tp = entry * (1 - stop / 100), entry * (1 + take / 100)
            else:
                sl, tp = entry * (1 + stop / 100), entry * (1 - take / 100)
        out.append(Event(i, side, round(sl, 2), round(tp, 2)))
    return out


def measure(df, signals: Iterable[Any], *, geom: Geometry,
            cost: CostModel | None = None, timeframe: str = "",
            n_trials: int = 1, sigma: np.ndarray | None = None,
            allow_overlap: bool = False) -> tuple[EdgeStats, list]:
    """
    ``(stats, trades)`` for a strategy's own signals over ``df``.

    This is the number the live gate compares against breakeven, and it is
    produced by exactly the code path :mod:`research.edge_report` prints -- the
    point of routing both through here is that a research verdict and a live
    refusal can never disagree.
    """
    evs = signal_events(df, signals, geom=geom, sigma=sigma)
    trades = label_events(df, evs, cost=cost or CostModel(),
                          max_bars=geom.max_bars,
                          bar_hours=bar_hours(timeframe),
                          allow_overlap=allow_overlap)
    return summarise(trades, n_trials=n_trials), trades


@dataclass(frozen=True)
class GateDecision:
    """A plan, the measurement behind it, and whether the frame was tradable."""

    plan: TradePlan | None
    stats: EdgeStats
    geometry: Geometry
    measured_bars: int

    @property
    def take(self) -> bool:
        return bool(self.plan is not None and self.plan.take)

    @property
    def verdict(self) -> str:
        return "TAKE" if self.take else "SKIP"

    @property
    def reasons(self) -> tuple[str, ...]:
        return self.plan.reasons if self.plan is not None else ("no plan",)

    def lines(self) -> list[str]:
        head = [f"gate {self.verdict}  ({self.geometry.describe()}, measured on "
                f"{self.stats.n} labelled trades over {self.measured_bars} bars)"]
        return head + (self.plan.explain() if self.plan is not None else
                       [f"  - {r}" for r in self.reasons])

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "take": self.take,
                "geometry": {"mode": self.geometry.mode,
                             "sl_sigma": self.geometry.sl_sigma,
                             "rr": self.geometry.rr,
                             "sl_pct": self.geometry.sl_pct,
                             "max_bars": self.geometry.max_bars},
                "measured_bars": self.measured_bars,
                "edge": {**self.stats.__dict__,
                         "verdict": self.stats.verdict,
                         "timeout_share": self.stats.timeout_share},
                "plan": self.plan.to_dict() if self.plan is not None else None,
                "reasons": list(self.reasons)}


class LiveGate:
    """
    Decide whether a pending signal is tradable, using measured history.

    ``n_trials`` must be the number of configurations that were searched to
    arrive at this geometry. It is not decoration: with ``require_search_proof``
    the gate refuses a geometry whose t-statistic does not clear the ceiling a
    coin flip reaches after that many attempts, which is the only defence a live
    system has against being handed the winner of somebody's grid search.
    """

    def __init__(self, *, geometry: Geometry | None = None,
                 cost: CostModel | None = None,
                 limits: RiskLimits | None = None,
                 timeframe: str = "", n_trials: int = 1,
                 require_edge: bool = True,
                 require_search_proof: bool = True):
        self.geometry = geometry or Geometry()
        self.cost = cost or CostModel()
        self.limits = limits or RiskLimits()
        self.timeframe = timeframe
        self.n_trials = max(1, int(n_trials))
        self.require_edge = bool(require_edge)
        self.require_search_proof = bool(require_search_proof)
        self._cache: tuple[tuple, EdgeStats, int] | None = None

    # -- measurement ---------------------------------------------------------

    def stats_for(self, df, signals: Sequence[Any]) -> EdgeStats:
        """Measured edge for this geometry, recomputed only when a bar closes."""
        key = (self.geometry.key(), len(df),
               int(df.index[-1].timestamp()) if len(df) else 0, len(signals))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        stats, _ = measure(df, signals, geom=self.geometry, cost=self.cost,
                           timeframe=self.timeframe, n_trials=self.n_trials)
        self._cache = (key, stats, len(df))
        return stats

    # -- decision ------------------------------------------------------------

    def evaluate(self, side: str, price: float, df, signals: Sequence[Any], *,
                 equity: float) -> GateDecision:
        """
        Price and score a pending entry at ``price``.

        ``df`` is the frame the strategy just fired on and ``signals`` its full
        signal history over that frame -- the gate measures the strategy against
        its own past rather than trusting a number recorded elsewhere.
        """
        stats = self.stats_for(df, signals)
        sigma = float("nan")
        if len(df):
            sg = sigma_series(df, self.geometry.sigma_length)
            finite = sg[np.isfinite(sg)]
            if finite.size:
                sigma = float(finite[-1])

        sl = tp = None
        if self.geometry.mode == "fixed":
            stop = self.geometry.sl_pct / 100.0
            take = self.geometry.target_pct / 100.0
            if side.upper() == "BUY":
                sl, tp = price * (1 - stop), price * (1 + take)
            else:
                sl, tp = price * (1 + stop), price * (1 - take)

        hold_h = (self.geometry.max_bars or stats.mean_bars or 0.0) * \
            bar_hours(self.timeframe)
        if not np.isfinite(hold_h):
            hold_h = 0.0
        plan = plan_trade(
            side, price, sigma, equity=equity, stats=stats,
            sl_sigma=self.geometry.sl_sigma, rr=self.geometry.rr,
            sl=sl, tp=tp, cost=self.cost, limits=self.limits,
            holding_hours=float(hold_h), require_edge=self.require_edge)

        if self.require_edge and self.require_search_proof and self.n_trials > 1:
            if not stats.survives_search:
                plan = replace(plan, take=False, reasons=plan.reasons + (
                    f"t {stats.t:+.2f} does not clear the {stats.t_ceiling:.2f} "
                    f"ceiling {self.n_trials} searched configurations reach by "
                    "chance, so this geometry is not a discovery",))
        if self.require_edge and plan.take and not stats.barrier_pure:
            plan = replace(plan, take=False, reasons=plan.reasons + (
                f"{stats.timeout_share * 100:.0f}% of the measured trades were "
                "closed by the clock, so the bracket is not what produced the "
                "result",))
        return GateDecision(plan=plan, stats=stats, geometry=self.geometry,
                            measured_bars=len(df))
