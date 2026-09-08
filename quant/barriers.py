"""
Two-barrier trade arithmetic — the part of a trade that is not an opinion.

A bracket order (entry, stop, target) is a first-passage problem: price wanders
until it touches one of two levels. That problem has an exact answer for a
driftless random walk, and the answer is uncomfortable:

    with no edge, expectancy is exactly minus the trading cost,
    for EVERY risk:reward ratio.

Proof, in the notation used throughout this module. Let ``rr`` be reward divided
by risk and ``c`` the round-trip cost in risk units. A driftless walk touches the
target first with probability ``p0 = 1 / (1 + rr)`` (below). Expectancy in risk
units is ``E = p*(rr - c) - (1 - p)*(1 + c) = p*(1 + rr) - (1 + c)``, so at
``p = p0`` it is ``1 - (1 + c) = -c``.

That single identity kills the most common retail heuristic. "Never take a trade
under 2:1" is not a rule about profit: widening the target lowers the hit rate by
exactly enough to cancel the bigger win. What decides a trade is the *edge*,
``p_hat - p0`` — how much the signal beats its own geometry's coin flip — and
whether that edge clears cost. Everything else in this module is bookkeeping
around that quantity.

Assumptions of the analytic results, stated because they are load-bearing:
geometric Brownian motion, continuous price monitoring, symmetric fills at the
barriers, no gaps, no funding. Real bars gap, real stops slip, and touch
detection happens at bar granularity. So the analytic ``p0`` is used as the
*null hypothesis* only — the number a signal must beat — while the operational
hit rate comes from :mod:`quant.labeling`, which walks real highs and lows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


# ══════════════════════════════════════════════════════════════════════════════
# Geometry
# ══════════════════════════════════════════════════════════════════════════════

def log_barriers(entry: float, sl: float, tp: float, side: str = "BUY"
                 ) -> tuple[float, float]:
    """
    ``(a, b)``: log-distance to the favourable and adverse barrier.

    ``a > 0`` and ``b < 0`` regardless of direction, so a short is analysed with
    the same formulae as a long — the mirror is taken here, once, rather than in
    every caller.
    """
    if entry <= 0 or sl <= 0 or tp <= 0:
        raise ValueError("entry, sl and tp must be positive prices")
    up, down = math.log(tp / entry), math.log(sl / entry)
    if side.upper() == "BUY":
        a, b = up, down
    else:
        a, b = -up, -down
    if a <= 0 or b >= 0:
        raise ValueError(
            f"{side} with entry={entry} tp={tp} sl={sl} is not a bracket: the "
            "target and stop must sit on opposite sides of the entry"
        )
    return a, b


def rr_from_prices(entry: float, sl: float, tp: float) -> float:
    """Reward-to-risk from three prices, in price distance (not log)."""
    risk = abs(entry - sl)
    if risk <= 0:
        raise ValueError("stop distance must be non-zero")
    return abs(tp - entry) / risk


# ══════════════════════════════════════════════════════════════════════════════
# First-passage probabilities
# ══════════════════════════════════════════════════════════════════════════════

def p_target_first(a: float, b: float, nu: float = 0.0,
                   sigma2: float = 1.0) -> float:
    """
    Probability of touching ``a`` before ``b`` for a drifting Brownian motion.

    ``nu`` is drift per bar and ``sigma2`` the per-bar variance, both of *log*
    price, so they compose over horizon the way returns do. Derived by optional
    stopping on the martingale ``exp(-theta X_t)`` with ``theta = 2 nu / sigma2``:

        1 = p e^{-theta a} + (1 - p) e^{-theta b}

    which rearranges to the expression below. ``expm1`` keeps it accurate as the
    drift term goes to zero, where the limit is the driftless ``|b| / (a + |b|)``.
    """
    if a <= 0 or b >= 0:
        raise ValueError("need a > 0 > b")
    if sigma2 <= 0:
        raise ValueError("sigma2 must be positive")
    theta = 2.0 * nu / sigma2
    if abs(theta) < 1e-12:
        return -b / (a - b)
    num, den = -math.expm1(-theta * b), math.expm1(-theta * a) - math.expm1(-theta * b)
    if den == 0.0:
        return -b / (a - b)
    return min(1.0, max(0.0, num / den))


def baseline_hit_rate(rr: float) -> float:
    """
    The hit rate a coin flip delivers at this reward:risk — the null hypothesis.

    Exactly ``1 / (1 + rr)`` in log space when target and stop are equidistant in
    log terms. Compare a measured hit rate against *this*, never against 50%:
    beating 50% at 0.5:1 reward:risk is not skill, it is geometry.

    ``rr`` must be the **log-space** ratio. Handing this function a price-space
    reward-to-risk understates the baseline -- 57.18% instead of 57.99% for a
    2.87%/3.83% long -- and so overstates the measured edge by the same amount.
    To score real trades use :func:`quant.labeling.mean_baseline`, which reads
    each trade's own log barriers instead of one summary ratio.
    """
    if rr <= 0:
        raise ValueError("rr must be positive")
    return 1.0 / (1.0 + rr)


def implied_drift(p_hat: float, a: float, b: float, sigma2: float) -> float:
    """
    Per-bar log drift that would explain an observed hit rate.

    Inverts :func:`p_target_first` by bisection. Useful as a sanity check with
    teeth: a hit rate implying 40 bps of drift per 4h bar is claiming BTC trends
    at ~900% a year in the signal's direction, which is a modelling error rather
    than a discovery.
    """
    if not 0.0 < p_hat < 1.0:
        raise ValueError("p_hat must be strictly between 0 and 1")
    # The drift that shifts a hit rate by a given amount scales as
    # sigma2 / barrier distance, because theta = 2 nu / sigma2 enters the
    # first-passage solution multiplied by the barriers. Bracketing at
    # |b| * sigma2 instead -- which is smaller by the barrier distance squared --
    # let the bisection saturate at its own bound and return that as an answer:
    # for a 2%/1.5% geometry at sigma2=1e-4 it reported -1.3e-4 for a hit rate
    # that needs -1.0e-3, understating the implied drift by 8x. So start from the
    # right scale and widen until the root is actually enclosed.
    span = sigma2 / max(abs(a), abs(b), 1e-12)
    lo, hi = -span, span
    for _ in range(80):
        if p_target_first(a, b, lo, sigma2) < p_hat < p_target_first(a, b, hi, sigma2):
            break
        lo, hi = lo * 2.0, hi * 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if p_target_first(a, b, mid, sigma2) < p_hat:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ══════════════════════════════════════════════════════════════════════════════
# Expectancy
# ══════════════════════════════════════════════════════════════════════════════

def breakeven_hit_rate(rr: float, cost_r: float = 0.0) -> float:
    """
    Hit rate at which the trade is a coin flip on money: ``(1 + c) / (1 + rr)``.

    ``cost_r`` is the round-trip cost in risk units — see
    :meth:`quant.costs.CostModel.in_risk_units`.
    """
    if rr <= 0:
        raise ValueError("rr must be positive")
    return (1.0 + cost_r) / (1.0 + rr)


def required_edge(rr: float, cost_r: float) -> float:
    """
    Edge over the coin flip that cost alone forces you to have: ``c / (1 + rr)``.

    Falls as reward:risk rises — a 3:1 trade needs a quarter the probability edge
    a 1:1 trade does — which is the *only* honest argument for a wide target, and
    it is an argument about cost, not about payoff.
    """
    if rr <= 0:
        raise ValueError("rr must be positive")
    return cost_r / (1.0 + rr)


def expectancy_r(p: float, rr: float, cost_r: float = 0.0) -> float:
    """
    Expected profit per trade in risk units: ``p (1 + rr) - (1 + c)``.

    One risk unit is what the stop costs, so ``0.05`` means five percent of the
    money risked, per trade, on average. Multiply by risk-per-trade to get the
    expected account return per trade.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be a probability")
    if rr <= 0:
        raise ValueError("rr must be positive")
    return p * (1.0 + rr) - (1.0 + cost_r)


def expectancy_from_edge(edge: float, rr: float, cost_r: float) -> float:
    """
    Same expectancy written in the variable that matters: ``e (1 + rr) - c``.

    ``edge`` is ``p_hat - baseline_hit_rate(rr)``. Equivalent to
    :func:`expectancy_r`; kept separate because it makes the trade-off explicit
    and because it is the form worth quoting to a human.
    """
    return edge * (1.0 + rr) - cost_r


@dataclass(frozen=True)
class BarrierMath:
    """Everything the geometry alone determines, computed once."""

    rr: float
    cost_r: float
    baseline: float
    breakeven: float
    required_edge: float

    @classmethod
    def of(cls, rr: float, cost_r: float) -> "BarrierMath":
        return cls(rr=rr, cost_r=cost_r,
                   baseline=baseline_hit_rate(rr),
                   breakeven=breakeven_hit_rate(rr, cost_r),
                   required_edge=required_edge(rr, cost_r))

    def expectancy(self, p_hat: float) -> float:
        return expectancy_r(p_hat, self.rr, self.cost_r)

    def edge(self, p_hat: float) -> float:
        return p_hat - self.baseline
