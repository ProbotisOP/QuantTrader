"""
The arithmetic the trading decision rests on.

These tests exist because the system used to take a 0.75:1 bracket with an
unmeasured hit rate and call it a trade. Each one pins a number that decision
now has to produce, so a future refactor cannot quietly restore the old
behaviour: the driftless baseline of a geometry, the breakeven once fees are
paid, the labelling rules that turn bars into outcomes, and the gate that says
no when the measurement does not clear the bar.

The load-bearing identity is asserted first and in several places: with no edge,
expectancy is exactly minus the cost at *every* reward-to-risk ratio. Any claim
that widening the target improves expectancy on its own is a claim this suite
rejects.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import quant as q
from quant.labeling import _EMPTY


# -- helpers -------------------------------------------------------------------

def frame(rows) -> pd.DataFrame:
    """OHLC frame from ``(open, high, low, close)`` tuples, hourly, UTC."""
    a = np.asarray(rows, dtype=float)
    idx = pd.date_range("2026-01-01", periods=len(a), freq="1h", tz="UTC")
    return pd.DataFrame({"open": a[:, 0], "high": a[:, 1],
                         "low": a[:, 2], "close": a[:, 3]}, index=idx)


class Sig:
    """The minimum a signal has to expose for the gate to label it."""

    def __init__(self, signal_ts, action, sl_pct=0.0, tp_pct=0.0):
        self.signal_ts, self.action = signal_ts, action
        self.sl_pct, self.tp_pct = sl_pct, tp_pct


# ==============================================================================
# barriers: the geometry's own arithmetic
# ==============================================================================

@pytest.mark.parametrize("rr", [0.5, 0.749, 1.0, 1.5, 2.0, 3.0, 7.0])
def test_baseline_is_one_over_one_plus_rr(rr):
    assert q.baseline_hit_rate(rr) == pytest.approx(1.0 / (1.0 + rr))


@pytest.mark.parametrize("rr", [0.5, 0.749, 1.0, 1.5, 2.0, 3.0, 7.0])
@pytest.mark.parametrize("cost", [0.0, 0.0313, 0.1, 0.25])
def test_no_edge_means_expectancy_is_minus_cost_at_every_rr(rr, cost):
    """
    The identity the whole project turns on. A coin flip at the geometry's own
    baseline loses exactly the round trip, however wide the target is set, so
    "at least 1.5R" is an argument about cost, never about payoff.
    """
    e = q.expectancy_r(q.baseline_hit_rate(rr), rr, cost)
    assert e == pytest.approx(-cost, abs=1e-12)


@pytest.mark.parametrize("rr", [0.5, 1.0, 1.5, 3.0])
@pytest.mark.parametrize("cost", [0.0, 0.05, 0.2])
def test_breakeven_and_required_edge_agree_with_expectancy(rr, cost):
    p = q.breakeven_hit_rate(rr, cost)
    assert q.expectancy_r(p, rr, cost) == pytest.approx(0.0, abs=1e-12)
    assert q.required_edge(rr, cost) == pytest.approx(p - q.baseline_hit_rate(rr))


def test_expectancy_from_edge_matches_the_direct_formula():
    for rr, edge, cost in ((1.5, 0.03, 0.05), (0.749, -0.01, 0.031), (3.0, 0.1, 0.2)):
        p = q.baseline_hit_rate(rr) + edge
        assert q.expectancy_from_edge(edge, rr, cost) == pytest.approx(
            q.expectancy_r(p, rr, cost))


def test_driftless_first_passage_is_the_distance_ratio():
    """With no drift, P(target first) is |b| / (a + |b|) in log space."""
    for a, b in ((0.02, -0.02), (0.03, -0.01), (0.005, -0.05)):
        assert q.p_target_first(a, b) == pytest.approx(abs(b) / (a + abs(b)))


def test_drift_moves_first_passage_the_right_way():
    a, b, var = 0.02, -0.02, 0.02 ** 2
    flat = q.p_target_first(a, b)
    assert q.p_target_first(a, b, nu=0.004, sigma2=var) > flat
    assert q.p_target_first(a, b, nu=-0.004, sigma2=var) < flat


def test_implied_drift_round_trips_through_first_passage():
    a, b, var = 0.02, -0.015, 0.01 ** 2
    for target in (0.35, 0.5, 0.62):
        nu = q.implied_drift(target, a, b, var)
        assert q.p_target_first(a, b, nu=nu, sigma2=var) == pytest.approx(
            target, abs=1e-6)


def test_log_barriers_are_signed_from_the_entry():
    a, b = q.log_barriers(100.0, 95.0, 110.0, "BUY")
    assert a > 0 and b < 0
    a2, b2 = q.log_barriers(100.0, 105.0, 90.0, "SELL")
    assert a2 > 0 and b2 < 0


def test_rr_from_prices_uses_price_distance_not_log_distance():
    assert q.rr_from_prices(100.0, 96.0, 108.0) == pytest.approx(2.0)
    assert q.rr_from_prices(100.0, 104.0, 92.0) == pytest.approx(2.0)


def test_a_barrier_on_the_wrong_side_is_rejected():
    with pytest.raises(ValueError):
        q.log_barriers(100.0, 110.0, 120.0, "BUY")


def test_implied_drift_is_not_clamped_by_its_own_search_bracket():
    """
    Regression: the bracket was |b| * sigma2 * 64, which is narrower than the
    drift a realistic geometry needs by roughly the barrier distance squared. The
    bisection then converged on its own bound and returned that, understating the
    implied drift by ~8x -- for a sanity check whose whole job is to say "that
    hit rate implies an absurd trend", silently reporting a small number is the
    worst available failure.
    """
    a, b, var = 0.02, -0.015, 1e-4
    old_bracket = abs(b) * var * 64                 # 9.6e-05, the broken bound
    nu = q.implied_drift(0.62, a, b, var)
    assert nu > 10.0 * old_bracket                  # measured 2.26e-03, 23x it
    assert q.p_target_first(a, b, nu, var) == pytest.approx(0.62, abs=1e-9)


# ==============================================================================
# costs: what the round trip is worth in risk units
# ==============================================================================

def test_cost_in_risk_units_is_the_round_trip_over_the_stop():
    c = q.CostModel(fee_pct=0.04, slippage_pct=0.02)
    assert c.in_risk_units(3.83) == pytest.approx(2 * 0.06 / 3.83)
    # The same fee schedule against a 15m-sized stop eats half the risk unit,
    # which is the arithmetic that made the old 0.25% default unplayable.
    assert c.in_risk_units(0.25) == pytest.approx(0.48)


def test_a_tighter_stop_costs_strictly_more_per_risk_unit():
    c = q.CostModel(fee_pct=0.04, slippage_pct=0.02)
    prev = math.inf
    for stop in (0.25, 0.5, 1.0, 2.0, 3.83, 8.0):
        cur = c.in_risk_units(stop)
        assert cur < prev
        prev = cur


def test_funding_is_charged_by_holding_time_and_side():
    c = q.CostModel(fee_pct=0.0, slippage_pct=0.0, funding_pct_per_8h=0.01)
    long_8h = c.in_risk_units(1.0, 8.0, "BUY")
    assert long_8h == pytest.approx(0.01)
    assert c.in_risk_units(1.0, 16.0, "BUY") == pytest.approx(2 * long_8h)
    assert c.in_risk_units(1.0, 8.0, "SELL") == pytest.approx(-long_8h)


def test_zero_cost_model_is_free():
    assert q.CostModel(fee_pct=0.0, slippage_pct=0.0).in_risk_units(2.0) == 0.0


# ==============================================================================
# stats: how much of a result is information
# ==============================================================================

def test_wilson_brackets_the_point_estimate_and_survives_the_edges():
    lo, hi = q.wilson_interval(60, 100)
    assert lo < 0.60 < hi
    for k, n in ((0, 40), (40, 40)):
        lo, hi = q.wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0
    assert q.wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_interval_narrows_as_the_sample_grows():
    widths = [q.wilson_interval(int(0.6 * n), n)[1] - q.wilson_interval(int(0.6 * n), n)[0]
              for n in (30, 100, 500, 5000)]
    assert widths == sorted(widths, reverse=True)


def test_wilson_lower_is_the_two_sided_lower_bound_and_tightens_with_n():
    """
    ``wilson_lower`` returns the lower end of the *two-sided* interval, so at 95%
    it is really a one-sided 97.5% bound. That is deliberate -- the gate spends
    money on this number, so the conservative reading is the right one -- but it
    is not interchangeable with a one-sided 95% bound, which sits higher (0.518
    against 0.502 at 60/100).
    """
    assert q.wilson_lower(60, 100) == q.wilson_interval(60, 100)[0]
    assert q.wilson_lower(60, 100) < 0.60
    assert q.wilson_lower(60, 100) < q.wilson_interval(60, 100, 0.90)[0]
    # More of the same evidence moves the bound toward the point estimate.
    assert q.wilson_lower(600, 1000) > q.wilson_lower(60, 100)
    assert q.wilson_lower(6000, 10000) > q.wilson_lower(600, 1000)


def test_required_samples_grows_as_the_edge_shrinks():
    needs = [q.required_samples(0.40 + e, 0.40) for e in (0.10, 0.05, 0.02, 0.01)]
    assert needs == sorted(needs)
    assert needs[-1] > 1000


def test_the_noise_ceiling_rises_with_the_size_of_the_search():
    """
    Anchored on 200,000-replication Monte Carlo rather than on the asymptotic
    form: E[max of 56 standard normals] is 2.29, where sqrt(2 ln 56) claims 2.84
    and the Gumbel correction claims 2.15. Undershooting here lowers the bar a
    searched result has to clear, so the constant is worth pinning.
    """
    assert q.expected_max_t(1) == pytest.approx(0.0)
    assert q.expected_max_t(56) == pytest.approx(2.29, abs=0.05)
    assert q.expected_max_t(1000) == pytest.approx(3.24, abs=0.05)
    assert q.expected_max_t(1000) > q.expected_max_t(56) > q.expected_max_t(4)


def test_deflated_t_charges_the_search_and_is_never_credited_back():
    assert q.deflated_t(3.0, 1) == pytest.approx(3.0)
    assert q.deflated_t(3.0, 56) < 3.0
    assert q.deflated_t(1.0, 1000) < 0.0


def test_t_stat_of_a_riskless_series_is_not_a_number():
    assert q.t_stat(np.zeros(50)) == 0.0
    assert q.t_stat(np.array([0.5])) == 0.0


def test_bootstrap_interval_brackets_the_sample_mean():
    rng = np.random.default_rng(3)
    x = rng.normal(0.05, 1.0, 800)
    lo, hi = q.bootstrap_ci(x)
    assert lo < x.mean() < hi


def test_z_for_matches_the_textbook_two_sided_values():
    assert q.z_for(0.95) == pytest.approx(1.96, abs=0.01)
    assert q.z_for(0.99) == pytest.approx(2.576, abs=0.01)


# ==============================================================================
# vol: a stop is a statement about volatility
# ==============================================================================

def _diffusion(n: int = 900, sigma: float = 0.01, sub: int = 24, seed: int = 7):
    """
    OHLC bars from a driftless diffusion with a known per-bar sigma.

    Each bar is walked in ``sub`` sub-steps so its high and low are the extremes
    of a real path rather than invented numbers — without that, range estimators
    cannot be compared with anything.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sigma / math.sqrt(sub), size=(n, sub))
    logp = np.log(30_000.0) + np.cumsum(steps.ravel()).reshape(n, sub)
    price = np.exp(logp)
    o = np.r_[30_000.0, price[:-1, -1]]
    return frame(np.c_[o, price.max(axis=1), price.min(axis=1), price[:, -1]])


@pytest.mark.parametrize("estimator", ["ewma", "parkinson", "rogers_satchell",
                                       "yang_zhang", "atr"])
def test_every_estimator_is_causal(estimator):
    """
    The value at bar ``i`` may not move when later bars change.

    A signal fires at the close of bar ``i`` and is filled at the open of
    ``i + 1``, so an estimator that peeks even one bar ahead makes every measured
    hit rate unreachable in live trading. Checked by truncating the frame: the
    last value of the short frame must equal the same index in the long one.
    """
    df = _diffusion(400)
    cut = 300
    call = {
        "ewma": lambda f: q.ewma_sigma(f["close"]),
        "parkinson": lambda f: q.parkinson_sigma(f["high"], f["low"]),
        "rogers_satchell": lambda f: q.rogers_satchell_sigma(
            f["open"], f["high"], f["low"], f["close"]),
        "yang_zhang": lambda f: q.yang_zhang_sigma(
            f["open"], f["high"], f["low"], f["close"]),
        "atr": lambda f: q.atr_pct(f["high"], f["low"], f["close"]),
    }[estimator]
    full, short = call(df), call(df.iloc[:cut])
    assert full[cut - 1] == pytest.approx(short[-1], rel=1e-12)


def test_yang_zhang_says_nothing_until_its_window_is_full():
    df = _diffusion(60)
    s = q.yang_zhang_sigma(df["open"], df["high"], df["low"], df["close"], 20)
    assert np.all(np.isnan(s[:20]))
    assert np.all(np.isfinite(s[21:]))
    with pytest.raises(ValueError):
        q.yang_zhang_sigma(df["open"], df["high"], df["low"], df["close"], 1)


def test_flat_bars_have_no_volatility_and_therefore_no_geometry():
    """
    Zero sigma is not a tight stop, it is the absence of a stop.

    ``sigma_barriers`` refuses rather than returning ``sl == entry``, which would
    divide by zero in sizing and hand the gate an infinite reward-to-risk.
    """
    flat = frame([(100.0, 100.0, 100.0, 100.0)] * 40)
    s = q.yang_zhang_sigma(flat["open"], flat["high"], flat["low"], flat["close"])
    assert s[-1] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="sigma must be positive"):
        q.sigma_barriers(100.0, s[-1])
    with pytest.raises(ValueError, match="sigma must be positive"):
        q.sigma_barriers(100.0, float("nan"))


def test_parkinson_recovers_the_sigma_of_a_constant_log_range():
    """With ln(H/L) fixed at r, the estimator must return r / (2 sqrt(ln 2))."""
    r = 0.02
    hi, lo = 100.0 * math.exp(r / 2), 100.0 * math.exp(-r / 2)
    df = frame([(100.0, hi, lo, 100.0)] * 30)
    s = q.parkinson_sigma(df["high"], df["low"], 20)
    assert s[-1] == pytest.approx(r / (2 * math.sqrt(math.log(2.0))), rel=1e-12)


def test_sigma_scales_with_the_square_root_of_the_horizon():
    assert q.sigma_horizon(0.01, 4) == pytest.approx(0.02)
    assert q.sigma_horizon(0.01, 1) == pytest.approx(0.01)
    assert q.sigma_horizon(0.01, 0) == pytest.approx(0.0)
    doubled = q.sigma_horizon(np.array([0.01, 0.02]), 2)
    assert doubled == pytest.approx(np.array([0.01, 0.02]) * math.sqrt(2))
    with pytest.raises(ValueError):
        q.sigma_horizon(0.01, -1)


def test_vol_percentile_is_a_probability_and_ranks_a_spike_at_the_top():
    sigma = np.r_[np.full(300, 0.01), [0.05]]
    p = q.vol_percentile(sigma, 250)
    finite = p[np.isfinite(p)]
    assert finite.size > 0
    assert np.all((finite >= 0.0) & (finite <= 1.0))
    assert p[-1] == pytest.approx(1.0)


def test_true_range_counts_a_gap_the_bar_range_would_miss():
    df = frame([(100.0, 101.0, 99.0, 100.0), (120.0, 121.0, 119.0, 120.0)])
    tr = q.true_range(df["high"], df["low"], df["close"])
    assert tr[0] == pytest.approx(2.0)          # first bar: its own range
    assert tr[1] == pytest.approx(21.0)         # |121 - 100|, not 121 - 119


def test_atr_is_quoted_in_percent_of_price():
    df = _diffusion(120)
    a = q.atr_pct(df["high"], df["low"], df["close"], 14)
    assert np.all(np.isnan(a[:13]))
    assert 0.0 < a[-1] < 10.0                   # percent, not price


def test_log_returns_has_no_value_for_the_first_bar():
    r = q.log_returns([100.0, 110.0, 99.0])
    assert np.isnan(r[0])
    assert r[1] == pytest.approx(math.log(1.1))
    assert q.log_returns([100.0]).size == 1


def _sigma_pair(sub: int, sigma: float = 0.01, n: int = 1500):
    """``(yang_zhang, close_to_close)`` estimates over the same simulated path."""
    df = _diffusion(n, sigma=sigma, sub=sub)
    yz = q.yang_zhang_sigma(df["open"], df["high"], df["low"], df["close"], 20)
    cc = pd.Series(q.log_returns(df["close"])).rolling(20).std(ddof=1).to_numpy()
    both = np.isfinite(yz) & np.isfinite(cc)
    return yz[both], cc[both]


def test_yang_zhang_is_the_quieter_estimator_on_a_path_with_known_sigma():
    """
    The efficiency claim in the vol module docstring, measured not asserted.

    Barrier distances are proportional to sigma, so noise in sigma is noise in
    every trade's geometry. Close-to-close throws the high and low away and pays
    for it: measured here its error is ~2.5x larger in sigma terms, which is the
    ~7x in variance terms the docstring quotes.
    """
    sigma = 0.01
    yz, cc = _sigma_pair(sub=400, sigma=sigma)
    err_yz = float(np.std(yz - sigma))
    err_cc = float(np.std(cc - sigma))
    assert err_cc > 2.0 * err_yz


@pytest.mark.parametrize("sub,low_by", [(40, 0.12), (400, 0.041), (2000, 0.024)])
def test_range_estimators_read_low_when_a_bar_holds_few_trades(sub, low_by):
    """
    The caveat that matters for live sizing, with the docstring's own numbers.

    A bar's printed high and low understate the extremes of the continuous path
    inside it, so every range estimator reads low, and the thinner the bar the
    worse it gets: 12% low at 40 trades a bar, 2.4% at 2,000. Sigma-sized stops
    are therefore *tighter* than the true diffusion sigma on illiquid bars — the
    dangerous direction, since a tighter stop raises cost in risk units and lowers
    the hit rate at the same time. Close-to-close, which uses no range at all,
    stays unbiased throughout.
    """
    sigma = 0.01
    yz, cc = _sigma_pair(sub=sub, sigma=sigma)
    assert float(np.mean(yz)) == pytest.approx(sigma * (1 - low_by), rel=0.15)
    assert float(np.mean(cc)) == pytest.approx(sigma, rel=0.05)


# ==============================================================================
# labelling: what the bars actually did
# ==============================================================================

def _trade(outcome, rr=1.5, cost=0.03, bars=5):
    """A labelled trade with a chosen outcome, for scoring tests."""
    r_gross = {q.TP: rr, q.SL: -1.0, q.TIMEOUT: 0.1}[outcome]
    return q.Trade(signal_idx=0, entry_idx=1, exit_idx=1 + bars, side="BUY",
                   entry=100.0, sl=99.0, tp=100.0 + rr, exit_price=100.0,
                   outcome=outcome, bars_held=bars, rr=rr, r_gross=r_gross,
                   cost_r=cost)


def test_a_signal_is_filled_at_the_open_of_the_following_bar():
    """
    Nothing at or after the fill informs the decision.

    Filling at the signal bar's close instead is the single most common way a
    backtest reads the future, and it is worth a large fake edge on any strategy
    that fires on an extreme.
    """
    df = frame([(100, 101, 99, 100), (102, 103, 101, 102), (103, 110, 102, 109)])
    trades = q.label_events(df, [q.Event(0, "BUY", 95.0, 108.0)])
    assert len(trades) == 1
    assert trades[0].entry == pytest.approx(102.0)      # open of bar 1
    assert trades[0].entry_idx == 1


@pytest.mark.parametrize("side,sl,tp", [("BUY", 95.0, 105.0),
                                        ("SELL", 105.0, 95.0)])
def test_a_bar_holding_both_barriers_is_recorded_as_a_stop(side, sl, tp):
    """
    The rule that keeps every measured hit rate honest.

    Bar data cannot say which level was touched first inside a bar. Assuming the
    target is the single most effective way to manufacture an edge that does not
    exist, so the loss is assumed. This biases every hit rate in the project
    *down*, which is the only safe direction.
    """
    df = frame([(100, 101, 99, 100), (100, 106, 94, 100), (100, 101, 99, 100)])
    trades = q.label_events(df, [q.Event(0, side, sl, tp)])
    assert trades[0].outcome == q.SL
    assert trades[0].exit_price == pytest.approx(sl)
    assert trades[0].r_gross == pytest.approx(-1.0)


def test_the_scan_starts_on_the_fill_bar_so_a_bar_can_reach_its_own_target():
    df = frame([(100, 101, 99, 100), (100, 106, 99.5, 105)])
    trades = q.label_events(df, [q.Event(0, "BUY", 95.0, 105.0)])
    assert trades[0].outcome == q.TP
    assert trades[0].exit_idx == 1
    assert trades[0].bars_held == 1


def test_a_trade_that_touches_nothing_is_closed_at_the_last_close():
    df = frame([(100, 101, 99, 100)] * 6)
    trades = q.label_events(df, [q.Event(0, "BUY", 90.0, 110.0)])
    t = trades[0]
    assert t.outcome == q.TIMEOUT
    assert t.exit_idx == 5
    assert t.exit_price == pytest.approx(100.0)
    # A time exit is scored on where price actually was, not as a win or a loss.
    assert t.r_gross == pytest.approx((100.0 - t.entry) / abs(t.entry - t.sl))


def test_the_time_stop_closes_the_trade_on_its_own_bar():
    """
    Without a time limit a wide stop hides losses in positions that never close.

    ``max_bars`` counts from the fill bar inclusive, so ``max_bars=3`` exits on
    the third bar held, at that bar's close.
    """
    df = frame([(100, 101, 99, 100)] * 10)
    trades = q.label_events(df, [q.Event(0, "BUY", 90.0, 110.0)], max_bars=3)
    assert trades[0].bars_held == 3
    assert trades[0].exit_idx == 3
    assert trades[0].outcome == q.TIMEOUT


def test_trades_do_not_share_bars_unless_overlap_is_asked_for():
    """
    Overlapping trades correlate their outcomes and inflate every t-statistic.

    Two signals one bar apart, both of which would run for many bars: by default
    the second is dropped because the first is still open, so a sample of n
    trades carries n trades' worth of information.
    """
    df = frame([(100, 101, 99, 100)] * 12)
    evs = [q.Event(0, "BUY", 90.0, 110.0), q.Event(1, "BUY", 90.0, 110.0)]
    assert len(q.label_events(df, evs, max_bars=6)) == 1
    assert len(q.label_events(df, evs, max_bars=6, allow_overlap=True)) == 2


def test_a_target_on_the_wrong_side_of_the_fill_is_dropped_not_mislabelled():
    df = frame([(100, 101, 99, 100), (100, 106, 94, 100), (100, 101, 99, 100)])
    assert q.label_events(df, [q.Event(0, "BUY", 105.0, 95.0)]) == []   # inverted
    assert q.label_events(df, [q.Event(0, "SELL", 95.0, 105.0)]) == []
    assert q.label_events(df, [q.Event(0, "BUY", 100.0, 110.0)]) == []  # sl at fill


def test_a_signal_on_the_last_bar_has_no_fill_bar():
    df = frame([(100, 101, 99, 100), (100, 101, 99, 100)])
    assert q.label_events(df, [q.Event(1, "BUY", 95.0, 105.0)]) == []
    assert q.label_events(df, [q.Event(-1, "BUY", 95.0, 105.0)]) == []


def test_r_net_is_the_gross_outcome_minus_the_cost_of_getting_it():
    df = frame([(100, 101, 99, 100), (100, 100.5, 99.5, 100), (100, 106, 99, 105)])
    cost = q.CostModel(fee_pct=0.04, slippage_pct=0.02)
    t = q.label_events(df, [q.Event(0, "BUY", 95.0, 105.0)], cost=cost)[0]
    assert t.outcome == q.TP
    assert t.r_gross == pytest.approx(1.0)          # 5 up, 5 down -> 1:1
    assert t.cost_r == pytest.approx(2 * 0.06 / 5.0)
    assert t.r_net == pytest.approx(t.r_gross - t.cost_r)
    assert t.won is True
    assert "TP" in t.describe()


def test_funding_is_charged_for_the_bars_a_trade_was_actually_held():
    df = frame([(100, 101, 99, 100)] * 8)
    cost = q.CostModel(fee_pct=0.0, slippage_pct=0.0, funding_pct_per_8h=0.01)
    long_ = q.label_events(df, [q.Event(0, "BUY", 95.0, 130.0)],
                           cost=cost, max_bars=4, bar_hours=4.0)[0]
    short = q.label_events(df, [q.Event(0, "SELL", 105.0, 70.0)],
                           cost=cost, max_bars=4, bar_hours=4.0)[0]
    assert long_.cost_r > 0.0            # longs pay when funding is positive
    assert short.cost_r < 0.0            # shorts are paid
    assert long_.cost_r == pytest.approx(-short.cost_r)


def test_walking_from_past_the_end_of_the_data_is_an_error():
    df = frame([(100, 101, 99, 100)] * 3)
    o, h, l, c = q.ohlc(df)
    with pytest.raises(IndexError):
        q.walk_barriers(h, l, c, 3, 95.0, 105.0)


def test_ohlc_reads_any_column_casing_and_says_so_when_a_column_is_missing():
    df = frame([(100, 101, 99, 100)] * 3)
    o, h, l, c = q.ohlc(df.rename(columns=str.capitalize))
    assert o[0] == pytest.approx(100.0) and h[0] == pytest.approx(101.0)
    with pytest.raises(KeyError, match="open"):
        q.ohlc(df.drop(columns=["open"]))


# ==============================================================================
# scoring: the verdict is allowed to say no
# ==============================================================================

def test_scoring_nothing_returns_the_empty_verdict_rather_than_dividing_by_zero():
    st = q.summarise([])
    assert st is _EMPTY
    assert st.n == 0
    assert st.timeout_share == 0.0
    assert st.significant is False
    assert st.verdict.startswith("UNDECIDED")


def test_a_time_exit_is_not_counted_as_a_win():
    """
    ``hit_rate`` is targets over *all* trades.

    Counting time exits as wins — or excluding them from the denominator — is how
    a strategy with a 25% target-touch rate gets reported at 60%.
    """
    st = q.summarise([_trade(q.TP)] * 20 + [_trade(q.SL)] * 10
                     + [_trade(q.TIMEOUT)] * 20)
    assert st.n == 50
    assert st.wins == 20 and st.stops == 10 and st.timeouts == 20
    assert st.hit_rate == pytest.approx(0.40)
    assert st.timeout_share == pytest.approx(0.40)


def test_the_baseline_scored_is_the_geometry_actually_traded():
    """
    The free hit rate comes from the trades' own log barriers, not from
    ``1 / (1 + mean_rr)``.

    ``_trade(rr=2.0)`` is 100 -> 102 against 100 -> 99, which is 2:1 in price but
    1.97:1 in log terms, so the coin flip pays 33.67% rather than 33.33%. Small
    here; 0.8pp at the shipped 3.83%/2.87% bracket, and always in the direction
    that flatters the measured edge.
    """
    st = q.summarise([_trade(q.TP, rr=2.0)] * 30 + [_trade(q.SL, rr=2.0)] * 30)
    assert st.mean_rr == pytest.approx(2.0)
    assert st.baseline == pytest.approx(0.336661, abs=1e-6)
    assert st.baseline > 1 / 3
    assert st.edge_pp == pytest.approx((0.5 - st.baseline) * 100)
    assert st.mean_cost_r == pytest.approx(0.03)


def test_the_same_percentages_hand_a_long_and_a_short_different_baselines():
    """
    At equal percentages a long's target is the shorter log distance, so the
    geometry gives a long 57.99% for free and a short 56.34%. A scorecard that
    collapses both into one ratio is wrong for any sample that is not balanced --
    and the old formula's 57.18% is what a 50/50 mix happens to average to, which
    is why the error was invisible.
    """
    def one(side):
        e = 100.0
        sl, tp = ((e * 0.9617, e * 1.0287) if side == "BUY"
                  else (e * 1.0383, e * 0.9713))
        return q.Trade(0, 1, 2, side, e, sl, tp, e, q.TP, 1, 2.87 / 3.83, 0.0, 0.0)

    long_only = q.mean_baseline([one("BUY")])
    short_only = q.mean_baseline([one("SELL")])
    balanced = q.mean_baseline([one("BUY"), one("SELL")])
    assert long_only == pytest.approx(0.5799, abs=1e-4)
    assert short_only == pytest.approx(0.5635, abs=1e-4)
    assert short_only < balanced < long_only
    assert balanced == pytest.approx(1 / (1 + 2.87 / 3.83), abs=2e-4)
    assert q.mean_baseline([]) != q.mean_baseline([])       # nan, not a number


def test_a_small_sample_is_undecided_however_good_it_looks():
    """29 straight wins is not an edge, it is 29 trades."""
    st = q.summarise([_trade(q.TP)] * 29)
    assert st.n < 30
    assert st.verdict.startswith("UNDECIDED")
    assert st.significant is False
    assert "need" in st.verdict


def test_a_losing_sample_is_named_no_edge():
    st = q.summarise([_trade(q.TP)] * 12 + [_trade(q.SL)] * 28)
    assert st.mean_r < 0
    assert st.verdict == "NO EDGE"


def test_a_result_produced_by_the_clock_is_not_reported_as_an_edge():
    """
    A large time-exit share earns its own verdict.

    When most trades are closed by the clock the profit comes from where price
    happened to be at bar N, not from the bracket that was sized and
    risk-managed. Reported as "EDGE" it would be a claim about a strategy nobody
    is running.
    """
    st = q.summarise([_trade(q.TP)] * 40 + [_trade(q.SL)] * 10
                     + [_trade(q.TIMEOUT)] * 20)
    assert st.significant is True
    assert st.barrier_pure is False
    assert st.verdict.startswith("TIME-EXIT DRIVEN")


def test_a_real_edge_is_named_one_and_the_search_is_still_charged_for():
    trades = [_trade(q.TP)] * 36 + [_trade(q.SL)] * 24
    unsearched = q.summarise(trades, n_trials=1)
    assert unsearched.significant and unsearched.barrier_pure
    assert unsearched.t > 2.0
    assert unsearched.t_ceiling == 0.0
    assert unsearched.survives_search is True
    assert unsearched.verdict == "EDGE"

    # The same trades, reached by searching 1000 configurations, are not a
    # discovery: noise alone reaches t = 3.26 after that many attempts.
    searched = q.summarise(trades, n_trials=1000)
    assert searched.t == pytest.approx(unsearched.t)
    assert searched.t_ceiling > 3.2
    assert searched.survives_search is False
    assert searched.verdict == "EDGE (not search-adjusted)"


def test_the_report_lines_name_every_number_the_decision_used():
    st = q.summarise([_trade(q.TP)] * 36 + [_trade(q.SL)] * 24, n_trials=56)
    text = "\n".join(st.lines())
    for token in ("trades", "hit rate", "baseline", "cost", "expectancy",
                  "t-stat", "n for detection", "verdict"):
        assert token in text
    assert "2.32" in text            # the 56-cell noise ceiling, printed
    assert text.isascii()            # printed on a cp1252 console


# ==============================================================================
# plan: turn a signal into a trade, or refuse it and say why
# ==============================================================================

def test_sigma_barriers_put_the_requested_ratio_in_log_space():
    """
    The ratio the first-passage math sees is the ratio that was asked for.

    Placing barriers by percent instead puts the requested ratio in price space,
    where the first-passage arithmetic no longer applies to it. In log space a
    1.5:1 request is exactly 1.5:1; in price space the same levels read higher,
    and the difference is pure convexity, not an edge.
    """
    entry, sigma = 100.0, 0.01
    sl, tp = q.sigma_barriers(entry, sigma, "BUY", sl_sigma=1.5, rr=1.5)
    a, b = q.log_barriers(entry, sl, tp, "BUY")
    assert a / abs(b) == pytest.approx(1.5, rel=1e-12)
    assert abs(b) == pytest.approx(1.5 * sigma, rel=1e-12)
    assert q.p_target_first(a, b) == pytest.approx(1 / 2.5, rel=1e-9)
    assert q.rr_from_prices(entry, sl, tp) > 1.5          # convexity, not edge


def test_sigma_barriers_are_mirrored_for_a_short():
    sl_b, tp_b = q.sigma_barriers(100.0, 0.01, "BUY")
    sl_s, tp_s = q.sigma_barriers(100.0, 0.01, "SELL")
    assert sl_s > 100.0 > tp_s
    assert math.log(sl_s / 100.0) == pytest.approx(-math.log(sl_b / 100.0))
    assert math.log(tp_s / 100.0) == pytest.approx(-math.log(tp_b / 100.0))


def test_the_stop_widens_with_the_square_root_of_the_holding_horizon():
    one = q.sigma_barriers(100.0, 0.01, "BUY", horizon_bars=1.0)
    four = q.sigma_barriers(100.0, 0.01, "BUY", horizon_bars=4.0)
    assert math.log(100.0 / four[0]) == pytest.approx(
        2 * math.log(100.0 / one[0]), rel=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"entry": 0.0}, {"sigma_bar": 0.0}, {"sigma_bar": -0.01},
    {"sl_sigma": 0.0}, {"rr": 0.0}, {"horizon_bars": 0.0},
])
def test_sigma_barriers_refuse_a_geometry_that_is_not_one(kwargs):
    args = {"entry": 100.0, "sigma_bar": 0.01, "sl_sigma": 1.5, "rr": 1.5,
            "horizon_bars": 1.0}
    args.update(kwargs)
    with pytest.raises(ValueError):
        q.sigma_barriers(args.pop("entry"), args.pop("sigma_bar"), "BUY", **args)


def test_size_is_derived_from_the_invalidation_distance():
    """
    The user rule, in code: do not move the stop farther away to avoid being
    stopped. If 74.2K is the invalidation level, the size is what changes.

    A stop twice as far away halves the quantity and risks the same money.
    """
    limits = q.RiskLimits(risk_pct=1.0, max_leverage=10.0)
    near = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=99.0, tp=102.0,
                        p_hat=0.6, p_lo=0.55, n_obs=500, limits=limits)
    far = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=98.0, tp=104.0,
                       p_hat=0.6, p_lo=0.55, n_obs=500, limits=limits)
    assert near.qty == pytest.approx(2 * far.qty)
    assert near.risk_usd == pytest.approx(100.0)
    assert far.risk_usd == pytest.approx(100.0)


def test_the_leverage_cap_cuts_the_quantity_and_leaves_the_stop_alone():
    """
    When 1% of equity cannot be risked over a 0.5% stop at 1x, the size gives
    way, not the stop. The plan says so out loud rather than silently risking
    less than it claims.
    """
    limits = q.RiskLimits(risk_pct=1.0, max_leverage=1.0)
    p = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=99.5, tp=101.0,
                     p_hat=0.7, p_lo=0.65, n_obs=500, limits=limits)
    assert p.sl == pytest.approx(99.5)                  # untouched
    assert p.leverage == pytest.approx(1.0)
    assert p.notional == pytest.approx(10_000.0)
    assert p.risk_usd < 100.0
    assert any("capped by" in r for r in p.reasons)


def test_a_geometry_that_cannot_be_priced_is_refused_not_guessed():
    p = q.plan_trade("BUY", 100.0, 0.0, equity=10_000.0)
    assert p.take is False
    assert p.verdict == "SKIP"
    assert p.qty == 0.0
    assert math.isnan(p.breakeven) and math.isnan(p.rr)
    assert p.reasons[0].startswith("no tradable geometry")
    assert "\n".join(p.explain()).isascii()


def test_a_stop_too_tight_to_survive_the_fee_schedule_is_refused():
    """
    The 15m configuration in one assertion: a 0.25% stop against a 0.12%
    round trip spends 48% of the risk unit on friction before price moves.
    """
    p = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=99.75, tp=100.60,
                     p_hat=0.9, p_lo=0.88, n_obs=5000,
                     cost=q.CostModel(fee_pct=0.04, slippage_pct=0.02),
                     limits=q.RiskLimits(risk_pct=1.0, max_leverage=10.0))
    assert p.cost_r == pytest.approx(0.48, rel=1e-6)
    assert p.cost_r > q.MAX_COST_R
    assert p.take is False
    assert any("too tight to survive" in r for r in p.reasons)


def test_the_gate_reads_the_lower_bound_not_the_point_estimate():
    """
    A point estimate above breakeven on a thin sample is indistinguishable from
    noise, and trading it is how a wide confidence interval becomes a drawdown.
    """
    common = dict(equity=10_000.0, sl=99.0, tp=101.5, n_obs=500,
                  cost=q.CostModel(fee_pct=0.04, slippage_pct=0.02),
                  limits=q.RiskLimits(risk_pct=1.0, max_leverage=10.0))
    p = q.plan_trade("BUY", 100.0, 0.01, p_hat=0.62, p_lo=0.30, **common)
    assert p.p_hat > p.breakeven                    # the point estimate agrees
    assert p.take is False                          # the bound does not
    assert any("does not clear breakeven" in r for r in p.reasons)
    ok = q.plan_trade("BUY", 100.0, 0.01, p_hat=0.62, p_lo=0.61, **common)
    assert ok.take is True
    assert any("clears breakeven" in r for r in ok.reasons)


def test_an_unmeasured_hit_rate_produces_a_refusal_not_a_traceback():
    """
    Regression: ``EdgeStats`` reports NaN when nothing could be labelled, and
    that NaN used to raise out of ``expectancy_r``. In the live loop the failure
    surfaced as "loop error; continuing" rather than as a logged SKIP, which is
    the difference between a system that refuses a trade and one that is broken.
    """
    p = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=99.0, tp=101.0,
                     stats=q.summarise([]),
                     limits=q.RiskLimits(risk_pct=1.0, max_leverage=10.0))
    assert p.take is False
    assert p.n_obs == 0
    assert math.isfinite(p.expectancy_r)
    assert any("not a sample" in r for r in p.reasons)


def test_a_sample_too_small_to_carry_information_is_refused():
    p = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=99.0, tp=101.5,
                     p_hat=1.0, p_lo=0.95, n_obs=q.MIN_TRADES_FOR_LIVE - 1,
                     limits=q.RiskLimits(risk_pct=1.0, max_leverage=10.0))
    assert p.take is False
    assert any("is not a sample" in r for r in p.reasons)


def test_bypassing_the_gate_is_recorded_in_the_plan_itself():
    p = q.plan_trade("BUY", 100.0, 0.01, equity=10_000.0, sl=99.0, tp=101.5,
                     require_edge=False,
                     limits=q.RiskLimits(risk_pct=1.0, max_leverage=10.0))
    assert p.take is True
    assert any("gate bypassed" in r for r in p.reasons)
    assert p.p_hat == pytest.approx(p.baseline)     # nothing was measured


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_liquidation_sits_on_the_losing_side_and_is_unreachable_at_one_x(side):
    assert q.plan._liq_price(100.0, 1.0, side) in (0.0, math.inf)
    liq = q.plan._liq_price(100.0, 5.0, side)
    assert (liq < 100.0) if side == "BUY" else (liq > 100.0)
    closer = q.plan._liq_price(100.0, 20.0, side)
    assert abs(closer - 100.0) < abs(liq - 100.0)


def test_the_disputed_trade_is_refused_with_its_own_arithmetic():
    """
    The trade the user rejected, priced by the system that used to take it.

    Entry 77,173, target 79,388 (+2.87%), stop 74,217 (-3.83%): a 0.749:1
    bracket. The point estimate of the measured hit rate, 60.24% over 493
    labelled 4h trades, is above the 58.96% breakeven -- which is exactly why the
    point estimate is not the number the gate reads. The lower bound of that same
    measurement is 55.86%, and 55.86% loses money at this geometry.
    """
    plan = q.plan_trade(
        "BUY", 77_173.0, 0.0, equity=10_000.0, sl=74_217.0, tp=79_388.0,
        p_hat=0.6024, p_lo=0.5586, n_obs=493,
        cost=q.CostModel(fee_pct=0.04, slippage_pct=0.02),
        limits=q.RiskLimits(risk_pct=1.0, max_leverage=1.0))
    assert plan.rr == pytest.approx(0.7493, abs=1e-4)
    assert plan.baseline == pytest.approx(0.5799, abs=1e-4)   # not 50%
    assert plan.cost_r == pytest.approx(0.0313, abs=1e-4)
    assert plan.breakeven == pytest.approx(0.5896, abs=1e-4)
    assert plan.required_edge == pytest.approx(0.0097, abs=1e-4)
    assert plan.p_hat > plan.breakeven
    assert plan.take is False
    assert plan.verdict == "SKIP"
    assert any("55.86%" in r and "58.96%" in r for r in plan.reasons)
    # The stop was never widened to make the trade fit; the size absorbed it.
    assert plan.sl == pytest.approx(74_217.0)
    assert plan.risk_usd == pytest.approx(100.0)


# ==============================================================================
# gate: one implementation for a live fill and a research verdict
# ==============================================================================

def _ramp(n: int = 120, step: float = 0.005) -> pd.DataFrame:
    """A frame that only goes up, so a 1:1 BUY bracket always reaches target."""
    rows, o = [], 100.0
    for _ in range(n):
        c = o * (1 + step)
        rows.append((o, o * (1 + step + 0.001), o * 0.999, c))
        o = c
    return frame(rows)


def _ts(df, i: int) -> int:
    return int(df.index[i].timestamp())


def test_fixed_mode_reproduces_the_bracket_it_was_configured_with():
    """
    Regression: the fixed-mode target used to be recomputed as ``sl_pct * rr``.

    With a 3.83% stop and TARGET_RR=1.5 the configured 2.87% target silently
    became 5.745% while still being described as the same geometry, so the
    numbers printed were not the numbers traded.
    """
    g = q.Geometry(mode="fixed", sl_pct=3.83, tp_pct=2.87)
    assert g.target_pct == pytest.approx(2.87)
    assert g.ratio == pytest.approx(2.87 / 3.83)
    assert "0.749:1" in g.describe()
    assert "sigma" not in g.describe()


def test_fixed_mode_without_an_explicit_target_falls_back_to_the_ratio():
    g = q.Geometry(mode="fixed", sl_pct=2.0, tp_pct=0.0, rr=1.5)
    assert g.target_pct == pytest.approx(3.0)
    assert g.ratio == pytest.approx(1.5)


def test_sigma_mode_describes_the_stop_in_sigmas_and_names_the_time_stop():
    g = q.Geometry(mode="sigma", sl_sigma=1.5, rr=1.5, max_bars=30)
    assert g.ratio == pytest.approx(1.5)
    assert g.describe() == "1.5 sigma stop at 1.5:1, 30 bar time stop"
    assert g.describe().isascii()
    assert q.Geometry(mode="sigma").key() != q.Geometry(mode="fixed").key()


def test_signal_events_price_barriers_from_the_fill_bar_not_the_signal_bar():
    df = _ramp(30)
    evs = q.signal_events(df, [Sig(_ts(df, 5), "BUY")],
                          geom=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0))
    entry = float(df["open"].iloc[6])
    assert len(evs) == 1
    assert evs[0].signal_idx == 5
    assert evs[0].sl == pytest.approx(round(entry * 0.99, 2))
    assert evs[0].tp == pytest.approx(round(entry * 1.01, 2))


def test_signal_events_drop_what_cannot_become_a_trade():
    df = _ramp(30)
    geom = q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0)
    cases = [Sig(_ts(df, 29), "BUY"),        # last bar: no fill bar exists
             Sig(_ts(df, 5) + 7, "BUY"),     # timestamp matches no bar
             Sig(_ts(df, 5), "HOLD"),        # not a direction
             Sig(None, "BUY")]               # not a signal at all
    assert q.signal_events(df, cases, geom=geom) == []
    assert len(q.signal_events(df, cases + [Sig(_ts(df, 5), "SELL")],
                               geom=geom)) == 1


def test_sigma_mode_skips_bars_whose_sigma_is_not_known_yet():
    """The first bars have no volatility estimate, so they have no geometry."""
    df = _ramp(60)
    geom = q.Geometry(mode="sigma", sigma_length=20)
    early = q.signal_events(df, [Sig(_ts(df, 3), "BUY")], geom=geom)
    late = q.signal_events(df, [Sig(_ts(df, 40), "BUY")], geom=geom)
    assert early == []
    assert len(late) == 1


def test_measure_is_exactly_labelling_by_hand():
    """
    The seam that keeps research and live honest.

    If these two paths could disagree, a strategy could pass a report and be
    refused live, or worse, the reverse.
    """
    df = _ramp(80)
    sigs = [Sig(_ts(df, i), "BUY") for i in range(0, 70, 2)]
    geom = q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0, max_bars=10)
    cost = q.CostModel(fee_pct=0.04, slippage_pct=0.02)
    stats, trades = q.measure(df, sigs, geom=geom, cost=cost, timeframe="4h",
                              n_trials=7)
    by_hand = q.label_events(df, q.signal_events(df, sigs, geom=geom),
                             cost=cost, max_bars=10, bar_hours=4.0)
    assert [t.__dict__ for t in trades] == [t.__dict__ for t in by_hand]
    assert stats.__dict__ == q.summarise(by_hand, n_trials=7).__dict__


def test_the_gate_takes_a_trade_the_bars_actually_support():
    """
    The gate is conservative, not broken: give it a frame where the target really
    does come first and it fills, with every number it used on the record.
    """
    df = _ramp(120)
    sigs = [Sig(_ts(df, i), "BUY") for i in range(0, 110, 2)]
    gate = q.LiveGate(geometry=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0),
                      cost=q.CostModel(fee_pct=0.04, slippage_pct=0.02),
                      limits=q.RiskLimits(risk_pct=1.0, max_leverage=1.0),
                      timeframe="4h", n_trials=1)
    d = gate.evaluate("BUY", float(df["close"].iloc[-1]), df, sigs,
                      equity=10_000.0)
    assert d.take is True
    assert d.verdict == "TAKE"
    assert d.stats.n > 30
    assert d.plan.sl_pct == pytest.approx(1.0)
    assert d.plan.expectancy_r > 0
    assert d.measured_bars == 120
    text = "\n".join(d.lines())
    assert "clears breakeven" in text and text.isascii()
    assert d.to_dict()["edge"]["verdict"] == "EDGE"


def test_the_gate_refuses_a_frame_it_has_no_measurement_for():
    df = _ramp(60)
    gate = q.LiveGate(geometry=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0),
                      timeframe="4h")
    d = gate.evaluate("BUY", 100.0, df, [], equity=10_000.0)
    assert d.take is False
    assert d.stats.n == 0
    assert any("not a sample" in r for r in d.reasons)


def test_the_measurement_is_cached_until_a_bar_closes():
    """
    Relabelling thousands of bars on every loop tick would make the gate too
    expensive to run before every fill, which is how it would end up skipped.
    """
    df = _ramp(80)
    sigs = [Sig(_ts(df, i), "BUY") for i in range(0, 70, 2)]
    gate = q.LiveGate(geometry=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0),
                      timeframe="4h")
    first = gate.stats_for(df, sigs)
    assert gate.stats_for(df, sigs) is first          # same bar, same object
    assert gate.stats_for(df.iloc[:-1], sigs) is not first
    assert gate.stats_for(df, sigs[:-1]) is not first


def test_a_geometry_reached_by_searching_is_not_credited_as_a_discovery():
    """
    The defence against being handed the winner of somebody else grid search.

    One set of trades -- 28 targets and 12 stops at 1:1, t = 2.73 -- read two
    ways. Pre-registered it is evidence. Selected as the best of 1,000
    configurations it is not: noise reaches t = 3.26 after that many attempts, so
    the same number now says less than a coin flip would have.
    """
    df = _ramp(120)
    sigs = [Sig(_ts(df, i), "BUY") for i in range(0, 110, 2)]
    trades = [_trade(q.TP, rr=1.0, cost=0.0)] * 28 +              [_trade(q.SL, rr=1.0, cost=0.0)] * 12
    kw = dict(geometry=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0),
              cost=q.CostModel(fee_pct=0.0, slippage_pct=0.0),
              limits=q.RiskLimits(risk_pct=1.0, max_leverage=1.0),
              timeframe="4h")

    def decide(n_trials, **extra):
        g = q.LiveGate(n_trials=n_trials, **kw, **extra)
        g.stats_for = lambda df_, s_, _st=q.summarise(trades, n_trials): _st
        return g.evaluate("BUY", 100.0, df, sigs, equity=10_000.0)

    honest = decide(1)
    assert honest.take is True
    assert honest.stats.t == pytest.approx(2.7255, abs=1e-3)

    searched = decide(1000)
    assert searched.stats.t == pytest.approx(honest.stats.t)
    assert searched.take is False
    assert any("does not clear the" in r and "ceiling" in r
               for r in searched.reasons)

    # Turning the proof off restores the fill without changing the measurement.
    off = decide(1000, require_search_proof=False)
    assert off.take is True
    assert off.stats.t == pytest.approx(searched.stats.t)


def test_a_result_the_clock_produced_is_not_filled():
    """
    A bracket whose trades are mostly closed by a time stop was not the thing
    that made the money, so the gate refuses it even when the arithmetic passes.
    """
    df = _ramp(120)
    sigs = [Sig(_ts(df, i), "BUY") for i in range(0, 110, 2)]
    gate = q.LiveGate(geometry=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0),
                      cost=q.CostModel(fee_pct=0.04, slippage_pct=0.02),
                      limits=q.RiskLimits(risk_pct=1.0, max_leverage=1.0),
                      timeframe="4h", n_trials=1)
    clean = gate.evaluate("BUY", 100.0, df, sigs, equity=10_000.0)
    assert clean.take is True

    # 69% hits, lower bound 60.8% -- comfortably past the 56% breakeven, so the
    # only thing left to refuse it on is that 31% of it came from the clock.
    rigged = q.summarise([_trade(q.TP, rr=1.0, cost=0.12)] * 90
                         + [_trade(q.TIMEOUT, rr=1.0, cost=0.12)] * 40)
    assert rigged.significant and not rigged.barrier_pure
    assert rigged.ci_lo > 0.56
    gate.stats_for = lambda df_, sigs_: rigged
    d = gate.evaluate("BUY", 100.0, df, sigs, equity=10_000.0)
    assert d.take is False
    assert any("closed by the clock" in r for r in d.reasons)


def test_turning_the_gate_off_is_visible_in_the_decision():
    df = _ramp(60)
    gate = q.LiveGate(geometry=q.Geometry(mode="fixed", sl_pct=1.0, tp_pct=1.0),
                      limits=q.RiskLimits(risk_pct=1.0, max_leverage=1.0),
                      timeframe="4h", require_edge=False)
    d = gate.evaluate("BUY", 100.0, df, [], equity=10_000.0)
    assert d.take is True
    assert any("gate bypassed" in r for r in d.reasons)
