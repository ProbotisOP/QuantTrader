"""
The decision layer: turn a signal into a trade, or refuse it and say why.

This module is the answer to a specific failure. The old path took a direction
from one bar's sign, hung a fixed +2.87% / -3.83% bracket on the fill, and sent
it. Nothing in that path knew the geometry's baseline hit rate, whether the
signal had ever beaten it, or what the round trip cost — so it could not tell a
positive-expectancy trade from a 0.75:1 coin flip, and it took both.

A :class:`TradePlan` refuses to exist without those numbers. It carries:

* barriers in **sigma**, so the stop tracks the regime instead of asserting one;
* the driftless baseline hit rate of its own log geometry — the coin flip it must
  beat, which is *not* 50%;
* cost in risk units, and therefore the breakeven hit rate;
* a measured hit rate with a Wilson lower bound, and expectancy computed from it;
* a size derived from the invalidation distance, never a stop widened to fit a
  size;
* a TAKE or SKIP verdict with the reasons attached.

The gate is deliberately conservative: it demands that the **lower** confidence
bound on the hit rate clear breakeven, not the point estimate. A point estimate
above breakeven on 40 trades is indistinguishable from noise, and trading it is
how a system converts a wide confidence interval into a real drawdown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .barriers import (expectancy_r, log_barriers, p_target_first,
                       rr_from_prices)
from .costs import CostModel
from .labeling import EdgeStats

MIN_TRADES_FOR_LIVE = 30       # below this, a hit rate is an anecdote
MAX_COST_R = 0.25              # a stop so tight that friction eats a quarter of it


@dataclass(frozen=True)
class RiskLimits:
    """Account-level constraints, mirroring the ``config`` defaults."""

    risk_pct: float = 1.0          # of equity risked per trade
    max_leverage: float = 1.0
    min_notional: float = 5.0      # exchange minimum order value, quote currency

    def risk_usd(self, equity: float) -> float:
        return equity * self.risk_pct / 100.0


def sigma_barriers(entry: float, sigma_bar: float, side: str = "BUY", *,
                   sl_sigma: float = 1.5, rr: float = 1.5,
                   horizon_bars: float = 1.0) -> tuple[float, float]:
    """
    ``(sl, tp)`` prices placed at multiples of sigma, in log space.

    The stop sits ``sl_sigma`` standard deviations of the *holding horizon* away
    (``sigma * sqrt(horizon_bars)``), and the target at ``rr`` times that log
    distance, so the reward-to-risk requested is the reward-to-risk the
    first-passage math sees.
    """
    if entry <= 0:
        raise ValueError("entry must be positive")
    if not math.isfinite(sigma_bar) or sigma_bar <= 0:
        raise ValueError(f"sigma must be positive and finite, got {sigma_bar}")
    if sl_sigma <= 0 or rr <= 0 or horizon_bars <= 0:
        raise ValueError("sl_sigma, rr and horizon_bars must be positive")
    d = sl_sigma * sigma_bar * math.sqrt(horizon_bars)
    if side.upper() == "BUY":
        return entry * math.exp(-d), entry * math.exp(rr * d)
    return entry * math.exp(d), entry * math.exp(-rr * d)


@dataclass(frozen=True)
class TradePlan:
    """A fully-priced trade with its own verdict. Frozen: plans do not drift."""

    side: str
    entry: float
    sl: float
    tp: float
    rr: float
    sl_pct: float
    tp_pct: float
    sigma_bar: float
    sl_sigma: float
    cost_r: float
    baseline: float
    breakeven: float
    p_hat: float
    p_lo: float
    n_obs: int
    edge: float
    required_edge: float
    expectancy_r: float
    expectancy_usd: float
    qty: float
    notional: float
    risk_usd: float
    leverage: float
    liq_price: float
    take: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def verdict(self) -> str:
        return "TAKE" if self.take else "SKIP"

    def explain(self) -> list[str]:
        return [
            f"{self.verdict}  {self.side} {self.entry:.2f}  "
            f"sl {self.sl:.2f} (-{self.sl_pct:.2f}%)  "
            f"tp {self.tp:.2f} (+{self.tp_pct:.2f}%)  rr {self.rr:.2f}:1",
            f"  sigma {self.sigma_bar * 100:.2f}%/bar, stop at "
            f"{self.sl_sigma:.2f} sigma",
            f"  hit rate {self.p_hat * 100:.2f}% (lower bound "
            f"{self.p_lo * 100:.2f}%, n={self.n_obs}) vs baseline "
            f"{self.baseline * 100:.2f}% and breakeven "
            f"{self.breakeven * 100:.2f}%",
            f"  edge {self.edge * 100:+.2f}pp, needs "
            f"{self.required_edge * 100:+.2f}pp; cost {self.cost_r:.3f}R",
            f"  expectancy {self.expectancy_r:+.4f}R = "
            f"{self.expectancy_usd:+.2f} per trade",
            f"  size {self.qty:.6f} ({self.notional:.2f} notional, "
            f"{self.leverage:.2f}x, risking {self.risk_usd:.2f})",
        ] + [f"  - {r}" for r in self.reasons]

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["reasons"] = list(self.reasons)
        d["verdict"] = self.verdict
        return d


def _size(entry: float, sl: float, equity: float, limits: RiskLimits
          ) -> tuple[float, float, float, bool]:
    """``(qty, notional, leverage, capped)`` from the invalidation distance.

    The stop distance is an input, never an output. If the resulting notional
    breaches the leverage cap the *quantity* is cut — the stop stays where the
    market says it should be. This is the whole of the user's rule "don't move
    your SL farther away just to avoid getting stopped".
    """
    risk_usd = limits.risk_usd(equity)
    dist = abs(entry - sl)
    if dist <= 0 or entry <= 0 or equity <= 0:
        return 0.0, 0.0, 0.0, False
    qty = risk_usd / dist
    cap = equity * limits.max_leverage / entry
    capped = qty > cap
    qty = min(qty, cap)
    notional = qty * entry
    return qty, notional, notional / equity, capped


def _liq_price(entry: float, leverage: float, side: str,
               maintenance: float = 0.005) -> float:
    """Isolated-margin liquidation price, ignoring fees. Unreachable under 1x."""
    if leverage <= 1.0:
        return 0.0 if side.upper() == "BUY" else math.inf
    move = 1.0 / leverage - maintenance
    return entry * (1.0 - move) if side.upper() == "BUY" else entry * (1.0 + move)


def plan_trade(side: str, entry: float, sigma_bar: float, *, equity: float,
               stats: EdgeStats | None = None, p_hat: float | None = None,
               p_lo: float | None = None, n_obs: int = 0,
               sl_sigma: float = 1.5, rr: float = 1.5, horizon_bars: float = 1.0,
               sl: float | None = None, tp: float | None = None,
               cost: CostModel | None = None, limits: RiskLimits | None = None,
               holding_hours: float = 0.0, require_edge: bool = True
               ) -> TradePlan:
    """
    Price a trade, score it, and decide.

    Barriers come from ``sigma_bar`` unless explicit ``sl``/``tp`` prices are
    passed, which is how the legacy fixed-percent path stays supported. The
    measured hit rate comes from ``stats`` (a :class:`~quant.labeling.EdgeStats`
    from real labelled bars) or from an explicit ``p_hat``/``p_lo`` pair.

    With ``require_edge=True`` — the default, and what the live path should use —
    the trade is taken only if the *lower* confidence bound on the hit rate
    clears breakeven on a sample large enough to mean something. With
    ``require_edge=False`` only the mechanics are checked, and a reason line
    records that the statistical gate was bypassed.
    """
    model = cost or CostModel()
    lim = limits or RiskLimits()
    if stats is not None:
        p_hat = stats.hit_rate if p_hat is None else p_hat
        p_lo = stats.ci_lo if p_lo is None else p_lo
        n_obs = stats.n if not n_obs else n_obs
    if not math.isfinite(float(p_hat if p_hat is not None else float("nan"))):
        n_obs = 0                      # nothing was measured, whatever n says
    reasons: list[str] = []

    try:
        if sl is None or tp is None:
            sl, tp = sigma_barriers(entry, sigma_bar, side, sl_sigma=sl_sigma,
                                    rr=rr, horizon_bars=horizon_bars)
        a, b = log_barriers(entry, sl, tp, side)
    except ValueError as exc:
        return _skip_plan(side, entry, sigma_bar, sl_sigma, str(exc))

    rr_price = rr_from_prices(entry, sl, tp)
    sl_pct = abs(entry - sl) / entry * 100.0
    tp_pct = abs(tp - entry) / entry * 100.0
    cost_r = model.in_risk_units(sl_pct, holding_hours, side)
    baseline = p_target_first(a, b)                  # driftless, this geometry
    breakeven = (1.0 + cost_r) / (1.0 + rr_price)    # money, price geometry
    # An unmeasured hit rate is not zero and not the baseline -- it is nothing.
    # ``EdgeStats`` reports NaN when no trade could be labelled (a frame still in
    # its sigma warmup, a strategy that has not fired yet), and feeding that
    # forward used to raise out of ``expectancy_r`` instead of producing a SKIP,
    # so the live loop logged a traceback where it should have logged a refusal.
    measured = p_hat is not None and math.isfinite(float(p_hat))
    p_point = baseline if not measured else float(p_hat)
    p_bound = (float(p_lo) if p_lo is not None and math.isfinite(float(p_lo))
               else 0.0)
    edge = p_point - baseline
    required = breakeven - baseline
    exp_r = expectancy_r(min(max(p_point, 0.0), 1.0), rr_price, cost_r)

    qty, notional, lev, capped = _size(entry, sl, equity, lim)
    liq = _liq_price(entry, lev, side)
    exp_usd = exp_r * abs(entry - sl) * qty

    ok = True
    if qty <= 0 or notional < lim.min_notional:
        ok = False
        reasons.append(f"size {notional:.2f} is below the {lim.min_notional:.2f} "
                       "minimum order value")
    if capped:
        reasons.append(f"size capped by {lim.max_leverage:.2f}x leverage, so the "
                       f"trade risks less than {lim.risk_pct:.2f}% of equity")
    if cost_r > MAX_COST_R:
        ok = False
        reasons.append(f"cost {cost_r:.3f}R exceeds {MAX_COST_R:.2f}R — the stop "
                       "is too tight to survive the fee schedule")
    if lev > 1.0 and ((side.upper() == "BUY" and sl <= liq)
                      or (side.upper() != "BUY" and sl >= liq)):
        ok = False
        reasons.append(f"stop {sl:.2f} sits beyond the {liq:.2f} liquidation "
                       f"price at {lev:.2f}x")
    if require_edge:
        if n_obs < MIN_TRADES_FOR_LIVE:
            ok = False
            reasons.append(f"{n_obs} labelled trades is not a sample; "
                           f"{MIN_TRADES_FOR_LIVE} is the floor before a hit "
                           "rate carries information")
        if p_bound <= breakeven:
            ok = False
            reasons.append(f"hit-rate lower bound {p_bound * 100:.2f}% does not "
                           f"clear breakeven {breakeven * 100:.2f}%")
        if exp_r <= 0.0:
            ok = False
            reasons.append(f"expectancy {exp_r:+.4f}R is not positive at a "
                           f"{p_point * 100:.2f}% hit rate")
        if ok:
            reasons.append(f"lower bound {p_bound * 100:.2f}% clears breakeven "
                           f"{breakeven * 100:.2f}%; expectancy {exp_r:+.4f}R "
                           f"on n={n_obs}")
    else:
        reasons.append("statistical gate bypassed (require_edge=False): "
                       "expectancy is asserted, not measured")

    return TradePlan(
        side=side.upper(), entry=entry, sl=sl, tp=tp, rr=rr_price, sl_pct=sl_pct,
        tp_pct=tp_pct, sigma_bar=sigma_bar, sl_sigma=sl_sigma, cost_r=cost_r,
        baseline=baseline, breakeven=breakeven, p_hat=p_point, p_lo=p_bound,
        n_obs=n_obs, edge=edge, required_edge=required, expectancy_r=exp_r,
        expectancy_usd=exp_usd, qty=qty, notional=notional,
        risk_usd=qty * abs(entry - sl), leverage=lev, liq_price=liq,
        take=ok, reasons=tuple(reasons))


def _skip_plan(side: str, entry: float, sigma_bar: float, sl_sigma: float,
               reason: str) -> TradePlan:
    """A refusal that still answers every question a plan is asked."""
    nan = float("nan")
    return TradePlan(
        side=side.upper(), entry=entry, sl=nan, tp=nan, rr=nan, sl_pct=nan,
        tp_pct=nan, sigma_bar=sigma_bar, sl_sigma=sl_sigma, cost_r=nan,
        baseline=nan, breakeven=nan, p_hat=nan, p_lo=0.0, n_obs=0, edge=nan,
        required_edge=nan, expectancy_r=nan, expectancy_usd=0.0, qty=0.0,
        notional=0.0, risk_usd=0.0, leverage=0.0, liq_price=nan, take=False,
        reasons=(f"no tradable geometry: {reason}",))
