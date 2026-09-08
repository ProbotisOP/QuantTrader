"""
``quant`` — the arithmetic a trade has to pass before it is allowed to exist.

Kept deliberately small and dependency-light (numpy and pandas only, no config,
no exchange, no framework) so that every consumer shares one implementation of
the same maths: the live agents, the FastAPI routes, the backtest strategies and
the research CLIs.

The pipeline, in the order a trade travels it:

1. :mod:`quant.vol` — bars in, a per-bar sigma of log price out. The regime.
2. :mod:`quant.plan` — sigma out, barriers in *sigma multiples*, plus a size
   derived from the invalidation distance.
3. :mod:`quant.barriers` — the geometry's own baseline hit rate, its breakeven,
   and expectancy in risk units. What the signal must beat.
4. :mod:`quant.labeling` — the real highs and lows walked forward from the fill,
   producing the hit rate the signal actually achieved.
5. :mod:`quant.stats` — how wide the uncertainty is, how many trades it would
   take to know, and how much of the result is search bias.
6. :mod:`quant.gate` — the same measurement applied *before* a live fill, so the
   loop refuses a trade the numbers do not support and says which number.

The one sentence version: *expectancy is ``edge * (1 + rr) - cost``, and with no
edge it is exactly ``-cost`` at every reward-to-risk ratio.* Nothing here is
willing to size a trade until ``edge`` has been measured on real bars.
"""
from .barriers import (BarrierMath, baseline_hit_rate, breakeven_hit_rate,
                       expectancy_from_edge, expectancy_r, implied_drift,
                       log_barriers, p_target_first, required_edge,
                       rr_from_prices)
from .costs import CostModel
from .gate import (BAR_HOURS, GateDecision, Geometry, LiveGate, bar_hours,
                   measure, signal_events, sigma_series)
from .labeling import (SL, TIMEOUT, TP, EdgeStats, Event, Trade, label_events,
                       mean_baseline, ohlc, summarise, walk_barriers)
from .plan import (MAX_COST_R, MIN_TRADES_FOR_LIVE, RiskLimits, TradePlan,
                   plan_trade, sigma_barriers)
from .stats import (bootstrap_ci, deflated_t, expected_max_t, required_samples,
                    t_stat, wilson_interval, wilson_lower, z_for)
from .vol import (atr_pct, ewma_sigma, log_returns, parkinson_sigma,
                  rogers_satchell_sigma, sigma_horizon, true_range,
                  vol_percentile, yang_zhang_sigma)

__all__ = [
    "atr_pct", "BAR_HOURS", "bar_hours", "BarrierMath", "baseline_hit_rate",
    "bootstrap_ci", "breakeven_hit_rate", "CostModel", "deflated_t",
    "EdgeStats", "Event", "ewma_sigma", "expectancy_from_edge",
    "expectancy_r", "expected_max_t", "GateDecision", "Geometry",
    "implied_drift", "label_events", "mean_baseline", "LiveGate", "log_barriers",
    "log_returns", "MAX_COST_R", "measure", "MIN_TRADES_FOR_LIVE", "ohlc",
    "p_target_first", "parkinson_sigma", "plan_trade", "required_edge",
    "required_samples", "RiskLimits", "rogers_satchell_sigma",
    "rr_from_prices", "sigma_barriers", "sigma_horizon", "sigma_series",
    "signal_events", "SL", "summarise", "t_stat", "TIMEOUT", "TP", "Trade",
    "TradePlan", "true_range", "vol_percentile", "walk_barriers",
    "wilson_interval", "wilson_lower", "yang_zhang_sigma", "z_for",
]
