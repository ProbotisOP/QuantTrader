"""
The statistics that decide whether a result is a result.

Three questions get asked of every measured edge here, and a system that skips
any of them will trade noise:

1. **How wide is the uncertainty?** A 58% hit rate over 43 trades has a 95%
   interval of roughly 43%-72%. That interval contains the coin flip, so the
   sample says nothing yet. :func:`wilson_interval` is used rather than the
   textbook normal interval because the normal one misbehaves badly at small
   samples and near 0 or 1 — exactly where trading samples live.

2. **How many trades would it take to know?** :func:`required_samples` answers
   it, and the answer is usually humbling: detecting a 2-point edge near a 57%
   baseline needs thousands of trades. A strategy whose edge is small *cannot* be
   validated on a few hundred trades, no matter how good the equity curve looks.

3. **How many things did we try?** Search inflates the best result. Picking the
   winner of a 56-cell parameter grid and quoting its t-statistic as if it were a
   single pre-registered test is the most common way a backtest lies.
   :func:`expected_max_t` gives the t you should expect from pure noise after N
   trials, and it is the bar a grid winner has to clear.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def z_for(confidence: float = 0.95, two_sided: bool = True) -> float:
    """Normal quantile for a confidence level."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    tail = (1.0 - confidence) / (2.0 if two_sided else 1.0)
    return _N.inv_cdf(1.0 - tail)


# ══════════════════════════════════════════════════════════════════════════════
# Proportions
# ══════════════════════════════════════════════════════════════════════════════

def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """
    Wilson score interval for ``k`` successes in ``n`` trials.

    Never leaves [0, 1] and stays sane at ``k = 0`` or ``k = n``, unlike the
    normal approximation. With ``n = 0`` the interval is the whole unit line,
    which is the correct statement of total ignorance.
    """
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"k={k} must be within 0..n={n}")
    z = z_for(confidence)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def wilson_lower(k: int, n: int, confidence: float = 0.95) -> float:
    """
    Lower confidence bound on a hit rate — the number to gate trades on.

    This is the lower end of the *two-sided* interval, so the default is in
    effect a one-sided 97.5% bound, not a 95% one. Deliberate: a fill is spent
    money, and the conservative reading is the one worth acting on. A one-sided
    95% bound sits about 1.6 points higher at n = 100.
    """
    return wilson_interval(k, n, confidence)[0]


def required_samples(p_alt: float, p_null: float, alpha: float = 0.05,
                     power: float = 0.80) -> int:
    """
    Trades needed to distinguish a hit rate of ``p_alt`` from ``p_null``.

    One-sided test of a single proportion:

        n = (z_alpha sqrt(p0 q0) + z_beta sqrt(p1 q1))^2 / (p1 - p0)^2

    Use it before running a strategy, not after. If the honest answer is 5,000
    trades and the strategy produces 200 a year, the edge is unverifiable on any
    useful timescale and the design needs a bigger edge, not more patience.
    """
    if not 0.0 < p_null < 1.0 or not 0.0 < p_alt < 1.0:
        raise ValueError("probabilities must be strictly inside (0, 1)")
    if p_alt == p_null:
        return -1                      # nothing to detect; no n suffices
    za = _N.inv_cdf(1.0 - alpha)
    zb = _N.inv_cdf(power)
    num = za * math.sqrt(p_null * (1 - p_null)) + zb * math.sqrt(p_alt * (1 - p_alt))
    return int(math.ceil((num * num) / ((p_alt - p_null) ** 2)))


# ══════════════════════════════════════════════════════════════════════════════
# Per-trade returns
# ══════════════════════════════════════════════════════════════════════════════

def t_stat(x) -> float:
    """
    t-statistic of a per-trade return series against zero.

    Reported everywhere in this project as the significance of an expectancy.
    Assumes trades are independent; overlapping positions violate that and
    inflate it, which is why the labelling in :mod:`quant.labeling` holds one
    position at a time.
    """
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if a.size < 2:
        return 0.0
    sd = a.std(ddof=1)
    if sd == 0.0:
        return 0.0 if a.mean() == 0.0 else math.inf * (1 if a.mean() > 0 else -1)
    return float(a.mean() / (sd / math.sqrt(a.size)))


def bootstrap_ci(x, confidence: float = 0.95, n_boot: int = 10_000,
                 seed: int = 0) -> tuple[float, float]:
    """
    Percentile bootstrap interval for the mean per-trade return.

    Makes no normality assumption, which matters because trade returns under a
    bracket are bimodal by construction (a win or a loss, little in between).
    """
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if a.size == 0:
        return float("nan"), float("nan")
    if a.size == 1:
        return float(a[0]), float(a[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(a, size=(n_boot, a.size), replace=True).mean(axis=1)
    tail = (1.0 - confidence) / 2.0 * 100.0
    return float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))


# ══════════════════════════════════════════════════════════════════════════════
# Search bias
# ══════════════════════════════════════════════════════════════════════════════

_EULER_GAMMA = 0.5772156649015329


def expected_max_t(n_trials: int) -> float:
    """
    t-statistic the best of ``n_trials`` independent noise runs will reach.

    The expected maximum of N standard normals, in the form used by the deflated
    Sharpe ratio literature (Bailey & López de Prado):

        E[max] ≈ (1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e))

    with γ the Euler–Mascheroni constant. Concretely: search 56 parameter cells
    on pure noise and the winner shows t ≈ 2.3. So "the best cell reached t = 2"
    is evidence *against* an edge, not for one — it did worse than noise typically
    does under the same search.

    The plain asymptotic ``sqrt(2 ln N)`` overshoots badly (2.84 at N = 56) and
    the Gumbel-corrected version of it undershoots at every N this project cares
    about. Measured against 200,000 Monte Carlo replications:

        N        simulated   this form   Gumbel-corrected   sqrt(2 ln N)
        10          1.5366      1.5746             1.3619         2.1460
        56          2.2920      2.3194             2.1460         2.8374
        1000        3.2415      3.2551             3.1165         3.7169

    Undershooting is the dangerous direction — it lowers the bar a searched
    result has to clear — so the form that tracks the simulation is the one
    used.
    """
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    a = _N.inv_cdf(1.0 - 1.0 / n)
    b = _N.inv_cdf(1.0 - 1.0 / (n * math.e))
    return max(0.0, (1.0 - _EULER_GAMMA) * a + _EULER_GAMMA * b)


def deflated_t(t_observed: float, n_trials: int) -> float:
    """
    Observed t minus the noise ceiling of the search that produced it.

    Positive means the result survives its own selection bias. This is a blunt
    instrument compared with a full deflated Sharpe ratio, but it is the right
    order of magnitude and it takes one line to compute.
    """
    return t_observed - expected_max_t(n_trials)
