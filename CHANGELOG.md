# Changelog

Phases follow the audit → fix → measure → research order. Each entry records what
changed, why, which files, which tests cover it, the measured result, and what
could regress.

Environment for every measurement below: `BTCUSDT 15m`, 19,999 bars,
2026-02-03 → 2026-08-30 (208.3 days), 0 gaps, 0 duplicates, forming bar dropped.
Costs `fee_pct=0.04`, `slippage_pct=0.02` (≈0.12% round trip) unless stated.
Reproduce with `python -m research.baseline --bars 20000 --zero-cost`.

---

## Phase 11 — A signal stops being a trade

Measurements in this phase are on `BTCUSDT 4h`, 11,999 bars,
2021-03-12 → 2026-09-02 (1,999 days), costs `fee_pct=0.04`, `slippage_pct=0.02`
(0.120% round trip) unless stated. Reproduce with
`python -m research.edge_report --timeframe 4h --bars 12000`.

**CHANGE** Added `quant/` — the decision layer. `barriers.py` (first-passage
probabilities and the drift a hit rate implies), `vol.py` (Yang-Zhang, Parkinson,
Rogers-Satchell, EWMA, realised-vol percentile), `costs.py` (fees, slippage,
funding, in R units), `labeling.py` (triple-barrier labelling and `EdgeStats`),
`stats.py` (Wilson intervals, required sample size, bootstrap, search-bias
deflation), `plan.py` (`plan_trade` — the sizing and go/no-go arithmetic),
`scoring.py`, `gate.py` (`LiveGate` — the same measurement applied before a fill).
**WHY** The live loop had no numbers. It took every signal the strategy emitted,
hung `config.TP_PCT` / `config.SL_PCT` on the fill, and sent it. Whether that
bracket's hit rate had ever been measured — let alone whether it cleared the
breakeven implied by its own reward-to-risk and the fee schedule — was not a
question the code was able to ask. The 4h default shipped a 2.87% target against
a 3.83% stop: **0.749:1**, which needs a 58.97% hit rate to break even after
costs, and nothing in the codebase had ever checked whether the strategy had one.
**FILES** `quant/*.py`
**TESTS** `tests/test_quant.py` (139)
**RESULT** Every entry now passes through `LiveGate.evaluate`, which labels the
strategy's own history over the frame it is trading, summarises it into a hit rate
with a Wilson lower bound, prices the pending trade against that measurement, and
returns TAKE or SKIP with the arithmetic attached. A refusal names the number that
failed:

```
gate SKIP  (3.83% stop at 0.749:1, measured on 493 labelled trades over 12000 bars)
  - hit-rate lower bound 55.86% does not clear breakeven 58.96%
```

**REGRESSION RISK** `QT_REQUIRE_POSITIVE_EV=0` restores the old
fill-everything behaviour, and logs a warning saying so at startup.

**CHANGE** `main.py`'s trading loop arms the gate and remembers the vetoed signal
bar in `vetoed_ts`.
**WHY** Without the watermark a SKIP re-logs its full arithmetic on every loop
tick until the next bar closes — at a 15s interval that is 960 identical blocks
per 4h bar.
**FILES** `main.py`, `config.py` (`BARRIER_MODE`, `SL_SIGMA`, `TARGET_RR`,
`SIGMA_LENGTH`, `REQUIRE_POSITIVE_EV`, `EDGE_TRIALS`)
**TESTS** `tests/test_config.py::test_describe_names_the_timeframe_and_geometry`
**RESULT** `config.describe()` now names the geometry actually in force —
`barriers=sigma 1.5sigma@1.5:1 require_ev=True`, or `barriers=fixed sl=3.83
tp=2.87` — instead of printing both and leaving the reader to guess.

**CHANGE** `GET /api/edge` exposes the same measurement the gate uses, cached per
(timeframe, geometry) in `_GATES`.
**WHY** A refusal that only exists in the log cannot be checked from the
dashboard.
**FILES** `api/routes.py`
**RESULT** Research verdict and live refusal come from one code path
(`quant.gate.measure`), so they cannot disagree. `research/edge_report.py` was
refactored onto it, and the trades it produces are byte-identical to
`label_events(signal_events(...))` + `summarise(...)`.

**CHANGE** `quant/stats.py::expected_max_t` replaced the Gumbel-corrected
`sqrt(2 ln N)` with the López de Prado form
`(1 − γ)Φ⁻¹(1 − 1/N) + γΦ⁻¹(1 − 1/(N e))`.
**WHY** The shipped form was biased **low at every N**, which is the dangerous
direction: it lowers the bar a searched result has to clear. Settled by
simulation, 200,000 replications:

```
N        simulated   this form   Gumbel-corrected   sqrt(2 ln N)
10          1.5366      1.5746             1.3619         2.1460
56          2.2920      2.3194             2.1460         2.8374
1000        3.2415      3.2551             3.1165         3.7169
```

**FILES** `quant/stats.py`
**TESTS** `tests/test_quant.py::test_the_noise_ceiling_rises_with_the_size_of_the_search`
**RESULT** `statistics.NormalDist.inv_cdf` supplies the quantile, so no scipy and
no bisection on `erf`. Every deflated-t figure printed before this change was
marginally generous and the gate was slightly too permissive; figures quoted in
Phase 7 should be read down by ~0.15 t at N = 56.
**REGRESSION RISK** A geometry that previously survived deflation by less than
0.15 t now does not. That is the intended direction.

**CHANGE** `quant/plan.py` treats an unmeasured hit rate as unmeasured.
**WHY** Real bug, found by the new tests. `EdgeStats` reports NaN when nothing
could be labelled — a frame still inside its sigma warmup, a strategy that has
not fired yet — and `min(max(nan, 0), 1)` is NaN, so `plan_trade` raised
`ValueError: p must be a probability` out of `expectancy_r`. `main.py` calls
`gate.evaluate` whenever signals exist, and signals can exist while none are
labellable, so the live loop logged `[trading] loop error; continuing` with a
traceback where it should have logged a refusal.
**FILES** `quant/plan.py`
**TESTS** `tests/test_quant.py::test_an_unmeasured_hit_rate_produces_a_refusal_not_a_traceback`,
`::test_the_gate_refuses_a_frame_it_has_no_measurement_for`
**RESULT** An empty measurement now yields a clean SKIP: `0 labelled trades is
not a sample; 30 is the floor before a hit rate carries information`.

**CHANGE** `quant/gate.py::Geometry.target_pct` honours an explicit `tp_pct`.
**WHY** Deriving the target from `rr` alone silently replaced a configured 2.87%
target with 5.75% and reported the result as the same geometry — the fixed mode
could not reproduce the legacy bracket it existed to measure.
**FILES** `quant/gate.py`
**TESTS** `tests/test_quant.py::test_fixed_mode_reproduces_the_bracket_it_was_configured_with`,
`::test_fixed_mode_without_an_explicit_target_falls_back_to_the_ratio`
**RESULT** `Geometry(mode="fixed", sl_pct=3.83, tp_pct=2.87).ratio` is 0.749, not
1.5, and `describe()` says `3.83% stop at 0.749:1`.

**CHANGE** `quant/barriers.py::implied_drift` widened its bisection bracket.
**WHY** The old bracket `abs(b) * var * 64` is 9.6e-05 for a 2%/1.5% barrier pair
at `var = 1e-4`; the true drift implying a 62% hit rate there is 2.26e-03, **23x
outside it**, so the solver returned the bracket edge and the inverse did not
invert.
**FILES** `quant/barriers.py`
**TESTS** `tests/test_quant.py::test_implied_drift_is_not_clamped_by_its_own_search_bracket`,
`::test_implied_drift_round_trips_through_first_passage`
**RESULT** `p_target_first(a, b, implied_drift(p, a, b, var), var) == p` to 1e-9.

**CHANGE** `quant/labeling.py::mean_baseline` computes the driftless baseline from
each trade's own **log** barriers instead of `1 / (1 + mean_rr)`.
**WHY** Found while writing this entry. `Trade.rr` is a price-space ratio, and
`baseline_hit_rate` is the log-space formula, so feeding one to the other
understated the free hit rate — 57.18% instead of 57.99% for a 2.87%/3.83% long —
and overstated every measured edge by the same amount, in the flattering
direction. It also made `research.edge_report` disagree with
`quant.plan.plan_trade` about the identical bracket, which is precisely what the
gate exists to prevent.
**FILES** `quant/labeling.py`, `quant/barriers.py` (docstring names the trap),
`research/edge_report.py` (header line)
**TESTS** `tests/test_quant.py::test_the_baseline_scored_is_the_geometry_actually_traded`,
`::test_the_same_percentages_hand_a_long_and_a_short_different_baselines`
**RESULT** At equal percentages the geometry hands a long 57.99% and a short
56.34%: a long's target is the shorter log distance. The old formula's 57.18% is
what a 50/50 mix averages to, which is why the error was invisible — on the
`vol_expansion` sample, which is nearly balanced, the correction moves the
baseline by 0.05pp. On a directional strategy it would move it by 0.8pp. In sigma
mode nothing changes at all, because `sigma_barriers` already places barriers
equidistant in log space, and the measured baselines come out at exactly
50.00 / 40.00 / 33.33 / 28.57 / 25.00% for RR 1 / 1.5 / 2 / 2.5 / 3.
**REGRESSION RISK** Every previously reported `edge_pp` in fixed-percent mode was
generous by up to 0.8pp.

### What the measurement says about the strategy that is shipped

**RESULT** `vol_expansion` on 4h, labelled with the shipped 3.83%/2.87% bracket.
11,999 bars, 2021-03-12 -> 2026-09-02, 507 signals -> 393 non-overlapping trades.
Split by the labelled trade's entry bar, TRAIN 50% / VALIDATION 25% / TEST 25%.
Breakeven for this geometry is **58.97%**:

```
split        trades   hit rate   95% CI            E[R]       t      n to detect
TRAIN           198     59.60%   [52.64, 66.19]  +0.0110R  +0.18         2,521
VALIDATION      108     53.70%   [44.33, 62.82]  -0.0921R  -1.09         1,331
TEST             87     60.92%   [50.41, 70.50]  +0.0342R  +0.37         1,045
FULL            393     58.27%   [53.34, 63.04]  -0.0122R  -0.28        11,606
```

Verdict on every split: **NO EDGE**. Not one lower bound reaches 58.97% — the
best is TRAIN's 52.64%, six points short — and expectancy on the full sample is
negative. The confidence intervals are the whole story: a 95% interval nine points
wide cannot resolve a one-point question. Detecting a real 59.6% against a 58.97%
breakeven needs 2,521 trades; at 4h this strategy produces about 70 a year, so the
honest answer is that the measurement cannot be completed in thirty-five years,
not that it came back negative.

**RESULT** A 20-cell barrier sweep on `vol_expansion` (stop in {1, 1.5, 2, 3}
sigma x RR in {1, 1.5, 2, 2.5, 3}, noise ceiling t = 1.90 for 20 charged trials)
rescues **0 of 20** cells. No geometry clears the ceiling while staying positive
on TEST. The bracket was never the problem.

**RESULT** The same sweep on `donchian_break`, 4h, is the only place in this
project where anything survives: **3 of 20** cells clear the noise ceiling and stay
positive on TEST.

```
stop   rr |    n    hit%   base%    edge    E[R]      t     dt | TEST n  TEST E  TEST t
  2s  2.5 |  355   36.90   28.57   +8.33  +0.2326  +2.60  +0.69 |     92  +0.0750   +0.44
  3s  1.5 |  342   47.37   40.00   +7.37  +0.1415  +2.09  +0.19 |     88  +0.0257   +0.19
  3s  2.0 |  257   43.19   33.33   +9.86  +0.2546  +2.74  +0.84 |     74  +0.1613   +0.94
```

The pattern is coherent — wide stops, wide targets, low hit rate, positive
expectancy — which is what a breakout is supposed to look like. It is still not
promotable, and it is worth being precise about why: the best cell's TEST
t-statistic is **+0.94 on 74 trades**. Clearing a screen is not significance.

**RESULT** The same 20 cells on 1h (39,999 bars, 2022-02-09 -> 2026-09-02) survive
**0 of 20**, and the closest cell is `3s/3.0` at +0.045R with a deflated t of
−1.21. An edge that vanishes on an adjacent timeframe is a property of the sample,
not of the market, so nothing was promoted and the shipped default is unchanged.

**RESULT** The disputed live trade — long at 77,173, target 79,388, stop 74,217 —
is pinned as a test, because it is the exact case the gate exists for:

```
reward-to-risk        0.749:1        2.87% up against 3.83% down
driftless baseline      57.99%       not 50%: the near barrier is hit more often
cost                   0.031R
breakeven               58.96%       = (1 + c) / (1 + rr), 58.97% at a rounded 0.749
required edge           +0.97pp      over the baseline, and that is all it needs
measured hit rate       60.24%       n = 493  -> clears breakeven
Wilson lower bound      55.86%                -> does not
verdict               SKIP
```

The point estimate passes and the lower bound does not. That gap is the argument:
493 trades cannot distinguish 60.24% from 58.96%.
**TESTS** `tests/test_quant.py::test_the_disputed_trade_is_refused_with_its_own_arithmetic`

**NOT AN EDGE** A 0.75:1 payoff is not itself the defect, and the common rule that
a trade needs "at least 1.5R or 2R" is an argument about cost, not about payoff.
With no edge, expectancy is exactly `−c` at *every* reward-to-risk:
`E_R = p(1 + rr) − (1 + c)` with `p = 1 / (1 + rr)` gives `−c`. Wide targets are
worth having because they amortise a fixed cost over a larger R — 0.126R at a
1-sigma stop against 0.041R at 3 sigma in the sweep above — not because they pay
more per win. What sinks the 0.749:1 bracket is that it needs 58.96% and no split
of the data can show 58.96%.

### Known, unfixed

**P0** `agents/pine_executor.py` runs `exec(compile(py_code, "<pine>", "exec"), ns)`
where `ns` has no `__builtins__` key, so CPython inserts the real builtins module.
Any Pine source posted to `POST /api/pine/execute` — which has no authentication —
can therefore call `__import__`, and the endpoint is remote code execution. The
default bind is `127.0.0.1`, which is the only thing containing it; `QT_BIND_HOST=0.0.0.0`
in a container publishes a shell. Not fixed in this phase because a real fix is a
restricted-builtins namespace plus an AST allow-list on the translated source,
which is its own phase.

---

## Phase 8 — Strategy architecture and a four-way comparison

**CHANGE** Added `backtest/strategy/` — a real strategy layer. `base.py` defines
the `Strategy` protocol, the `StrategySignal` value type, a name registry, and
`BaseStrategy.last_closed_index` so the repainting guard lives in one place.
`features.py` is a vectorised causal feature library. `library.py` holds four
strategies. `Backtester` now accepts `strategy=` or `BacktestConfig.strategy_name`.
**WHY** All trading logic lived inside one 370-line `analyse()` function welded
to the engine, so testing a different entry meant forking the engine. Phase 7
established that the incumbent entry has no edge, which makes "swap the entry
cheaply" the blocking requirement, not a nice-to-have.
**FILES** `backtest/strategy/{__init__,base,features,library}.py`,
`backtest/engine/backtester.py`, `backtest/config.py`
**TESTS** `tests/test_strategies.py` (57), `tests/test_features.py` (31)
**RESULT** `VolExpansion` reproduces the legacy `analyse()` signals **exactly** —
402 signals, identical `(signal_ts, action)` sets, asserted in
`test_vol_expansion_port_reproduces_the_legacy_signals`. Adding a strategy is now
one file.
**REGRESSION RISK** Low: `strategy_name=None` keeps the legacy path byte-identical.

**CHANGE** `features.py` uses Wilder's RMA (alpha = 1/length) for RSI, ATR and
ADX, not an EMA.
**WHY** That is what TradingView's `ta.rsi`/`ta.atr`/`ta.adx` use.
`agents/pine_executor.py` uses an EMA for these, which is why pasted TradingView
strategies disagree with TradingView there.
**FILES** `backtest/strategy/features.py`
**TESTS** `tests/test_features.py::test_rma_uses_wilder_alpha_not_the_ema_alpha`
**REGRESSION RISK** None — new code path; the Pine executor is untouched.

**CHANGE** `features.ema`/`rma` skip leading NaNs before seeding.
**WHY** Recursive smoothers are usually fed another indicator's output, which
starts with NaNs. Seeding from `arr[:length]` unconditionally made the seed NaN
and silently blanked the entire series — caught immediately: `vol_expansion`
returned 0 signals on 10,000 bars.
**FILES** `backtest/strategy/features.py`
**TESTS** `tests/test_features.py::test_smoothers_survive_leading_nans`
**REGRESSION RISK** None.

**CHANGE** `CandleFeed.stream(with_history=False)`; the backtester only builds
the per-bar history slice for the incremental path.
**WHY** `stream()` copied up to `n` candles on every bar — O(n²), about 1.8
billion element copies at 60k bars — even when the caller never read it.
**FILES** `backtest/data/feed.py`, `backtest/engine/backtester.py`
**TESTS** covered by `tests/test_no_lookahead.py` (both paths still agree)
**RESULT** 60,000-bar run: **>600s (timed out) → 1.5s**. Combined with Phase 4,
a 20k-bar backtest is 3.2s and a 60k-bar backtest 1.5s.
**REGRESSION RISK** Low. `stream()` still defaults to `with_history=True`.

**CHANGE** Added `max_holding_bars` (time-based exit, `close_reason="TIME"`) and
per-signal `sl_pct`/`tp_pct` overrides.
**WHY** Mean-reversion entries expect to be right within a few bars; with no
clock they sit in a losing position until the stop, hiding the failure and
inflating exposure.
**FILES** `backtest/config.py`, `backtest/engine/backtester.py`
**TESTS** `test_max_holding_bars_forces_a_time_exit`,
`test_no_time_exit_when_disabled`, `test_per_signal_geometry_override_is_used`
**REGRESSION RISK** None — `0` disables it, which is the default.

**CHANGE** The end-of-run log line no longer formats metrics with `:.2f` blindly.
**WHY** `sharpe` can legitimately be `None` since Phase 3, and
`metrics.get('sharpe', 0)` returns `None` when the key exists. Every backtest on
a sample too short for a Sharpe crashed with `TypeError`. Found by the new tests,
not in production.
**FILES** `backtest/engine/backtester.py`
**REGRESSION RISK** None.

### Experiment 5 — four strategies, one protocol

`research/compare.py`. Objective: **highest win rate**, gated on TRAIN by
`trades >= min_trades`, `expectancy_pct > 0`, and `expectancy_t_stat >= 2.0`.
Grid deliberately coarse — 80 cells (`sl_pct` × R:R × `max_holding_bars`),
including the `rr < 1` high-win-rate corner so the gates are tested against it.

| strategy | hypothesis |
|---|---|
| `vol_expansion` | momentum follows a volatility spike (incumbent, control) |
| `bb_fade` | price reverts after stretching past a band, with the trend |
| `rsi2_pullback` | deep 2-period oversold inside an uptrend bounces |
| `donchian_break` | channel breakouts continue (low-win-rate control) |

**Result: 0 of 320 configurations passed the gates**, on 208 days and again on
625 days / 59,999 bars with `min_trades=60`. Nothing promoted.

The high win rates the objective was asked for do exist — they are just not
profitable. Best win rate per strategy on TRAIN (208 days, taker costs):

| strategy | geometry | win rate | expectancy %/trade | return % |
|---|---|---|---|---|
| `bb_fade` | sl 1.0 / tp 0.5 | **70.75%** | −0.0387 | −4.26 |
| `rsi2_pullback` | sl 2.0 / tp 1.0 | 65.62% | −0.1312 | −4.27 |
| `donchian_break` | sl 1.0 / tp 0.5 | 62.26% | −0.1525 | −48.21 |
| `vol_expansion` | sl 0.5 / tp 0.25 | 59.79% | −0.1484 | −43.52 |

Win rate rose from the baseline's 24.86% to 70.75%. Expectancy did not improve.

### Experiment 6 — is `bb_fade` cost-bound or edge-free?

`bb_fade` was the only strategy whose loss (−0.0387%) was smaller than the
round-trip cost (0.12%), implying a positive raw edge. Cost sweep on TRAIN
(208 days, 106 trades):

| round trip | win % | expectancy %/trade | t | return % |
|---|---|---|---|---|
| 0.00% | 70.48 | +0.0571 | 0.85 | +5.92 |
| 0.03% | 70.75 | +0.0363 | 0.55 | +3.67 |
| 0.06% | 70.75 | +0.0113 | 0.17 | +0.96 |
| 0.12% | 70.75 | −0.0387 | −0.58 | −4.26 |

Breakeven cost ≈ 0.065% round trip — maker-only territory. Promising, so it was
re-tested on 625 days (3× the sample):

| costs | span | trades | win % | expectancy | t | return % |
|---|---|---|---|---|---|---|
| zero | TRAIN | 201 | 66.67 | **0.0000** | **0.00** | −0.50 |
| zero | FULL | 438 | 68.72 | +0.0308 | 0.93 | +13.24 |
| maker 0.04% | FULL | 439 | 67.65 | −0.0152 | −0.45 | −7.46 |
| taker 0.12% | FULL | 439 | 66.97 | −0.0954 | −2.83 | −34.96 |

**The lead evaporated.** Zero-cost expectancy on the larger TRAIN span is exactly
0.0000 with t = 0.00. The +0.0571% (t = 0.85) seen on 208 days was noise, and
tripling the sample removed it. This is the significance gate doing its job.

**Conclusion.** Four entries spanning opposite hypotheses, 320 configurations,
two sample sizes: none has a per-trade edge distinguishable from zero.
`bb_fade` is the least bad — its raw edge is approximately zero rather than
negative, so it is cost-neutral at best. Nothing promoted; shipped defaults
unchanged.

---

## Phase 10 — Telegram delivery guard

**CHANGE** Added a circuit breaker, a send floor, and response handling to
`agents/telegram_notifier.py`. `_guard()` gates every send; `_handle_response()`
interprets the result and updates the breaker.

* 401 / 403 → pause 3600s. A bad token or a blocked bot cannot be fixed by
  retrying, so retrying is the wrong response.
* 429 → pause for Telegram's own `retry_after` (body, then `Retry-After` header).
* anything else → pause after 3 consecutive failures, exponential to a 60s cap.
* minimum 1s between sends, since Telegram rate-limits a single chat to roughly
  one message per second.

**WHY** A dead token produced one 401 per trade, roughly one per second without
end. Nothing tracked failure state, so every send was attempted unconditionally.
**FILES** `agents/telegram_notifier.py`
**TESTS** `tests/test_telegram_guard.py` (21)
**RESULT** Live boot with the invalid token: **1 attempt, then paused** — was
hundreds. Log line: `pausing notifications for 3600s (HTTP 401 — check
TELEGRAM_BOT_TOKEN; retrying will not help)`.
**REGRESSION RISK** After a genuine outage, notifications stay paused for up to
60s (3600s for auth errors). `reset_circuit()` clears it; state is visible at
`/api/telegram/status`.

**CHANGE** `logging.getLogger("httpx").setLevel(WARNING)`, and failure logs print
`resp.status_code` plus the API `description` instead of `resp.text`.
**WHY** httpx logs the full request URL at INFO, and a Telegram URL embeds the
bot token — so the credential was printed in plain text on every request line.
**FILES** `agents/telegram_notifier.py`
**TESTS** `test_failure_logs_do_not_contain_the_token`,
`test_httpx_url_logging_is_suppressed`
**RESULT** `grep -c "api.telegram.org/bot"` on a full boot log: **0** (was one
line per attempt).

**CHANGE** `_trading_loop` initialises `prev_closed` from the paper trader's
running total instead of `0`.
**WHY** This was the root cause of the burst. The startup replay produces trades
before the loop begins, so on the first tick every replayed trade looked newly
closed and fired an alert — 36 notifications on boot.
**FILES** `main.py`
**RESULT** Boot log now reads `[trading] loop started on 4h, 36 replayed trade(s)
will not be alerted`.

**CHANGE** `_notify_changes` caps a burst at 3 individual close alerts per tick
and logs the count of the rest.
**WHY** Several trades can close between ticks; one API call each would trip the
per-chat rate limit even with a healthy token.
**FILES** `main.py`

**CHANGE** `_persist_chat_id` writes `runtime_state.json` instead of rewriting
`.env`, and logs on failure.
**WHY** The old version had `except Exception: pass` and only replaced an
existing `TELEGRAM_CHAT_ID=` line — if the key was absent the discovered value
was silently discarded. An application editing its own credential file is also a
footgun.
**FILES** `agents/telegram_notifier.py`, `.gitignore`
**TESTS** `test_chat_id_is_persisted_outside_the_env_file`,
`test_persist_failure_is_logged_not_swallowed`

**CHANGE** `/api/telegram/status` now returns a `delivery` block with `paused`,
`resumes_in_sec`, `consecutive_failures`, `suppressed`, `reason`.
**WHY** A paused notifier is otherwise indistinguishable from a quiet market.
**FILES** `api/routes.py`, `agents/telegram_notifier.py`

---

## Phase 9 — Timeframe becomes configuration, end to end

**CHANGE** Rewrote `config.py` as an env-driven, self-validating `Config`.
Arbitrary timeframes, per-timeframe candle limits, strategy name, costs, risk
limits, bind address, loop intervals, log level — all `QT_*` environment
variables. Invalid values raise at import with a message naming the problem.
**WHY** The old `Config` was a frozen dataclass of hard-coded literals: symbol,
exactly three timeframes, fixed candle counts. Trading 4h instead of 15m required
editing source in five files. Validation was absent, so a typo'd timeframe
reached the exchange and failed later with an opaque error.
**FILES** `config.py`
**RESULT** `QT_TIMEFRAMES=4h QT_SIGNAL_TIMEFRAME=4h QT_TP_PCT=2.87 QT_SL_PCT=3.83`
switches the whole system to 4h with no code change. Bad input is rejected:
`unsupported timeframe(s) ['7m']`, `SIGNAL_TIMEFRAME '1d' must be one of [...]`.
**REGRESSION RISK** `TF_ENTRY`/`TF_EXECUTION`/`TF_TREND` kept as properties for
existing call sites. Defaults reproduce the previous behaviour exactly.

**CHANGE** `DataStore` is keyed by timeframe, hands out snapshots, and reports
staleness. Added `upsert_bar`, `health()`, `price_age_sec()`, `is_stale()`,
`knows()`, `bar_count()`, `last_bar_time()`.
**WHY** Three problems in one class. It had three hard-coded DataFrame
attributes. `get_price`/`get_candles` bypassed the asyncio lock entirely, making
it decorative, and `get_candles` returned the live object that the WebSocket
handler mutated in place while the REST refresh replaced it wholesale.
`last_update_ts` was recorded and never read, so a dead feed served a frozen
price indefinitely.
**FILES** `data/data_store.py`
**RESULT** Readers cannot observe a half-written frame. `/status` and `/health`
now expose feed age and a stale flag; `/health` returns 503 when stale.
**REGRESSION RISK** `get_candles` returns a shallow copy — callers that relied on
mutating the store's frame in place will no longer affect it. That was the bug.

**CHANGE** `upsert_bar` rejects a row missing any OHLCV column.
**WHY** `data/binance_ws.py` wrote a 5-key dict into a 7-column frame, so
`trades` and `taker_buy_base` became NaN on every live candle.
**FILES** `data/data_store.py`, `data/binance_ws.py`
**RESULT** A partial bar is refused and logged instead of silently poisoning the
frame.

**CHANGE** Rewrote `data/binance_ws.py`: catch-all retry, streams every
configured timeframe, REST backfill on reconnect, payload validation, bars for
unknown timeframes logged rather than dropped silently, `CancelledError`
propagated.
**WHY** The retry wrapper caught only `ConnectionClosed` and `OSError`; anything
else escaped the task and killed the price feed permanently with nothing logged
afterwards. Only 5m and 15m were streamed regardless of configuration, and gaps
from a disconnect were never recovered.
**FILES** `data/binance_ws.py`
**REGRESSION RISK** More streams open when more timeframes are configured.

**CHANGE** Rewrote `data/historical.py`: pages past the exchange's 1000-bar cap,
runs the same validation as the backtest loader (dedupe, OHLC bounds, sort, drop
forming bar, report gaps), backs off on 429/418/5xx.
**WHY** `CANDLE_LIMITS` above 1000 silently returned 1000 bars. The live path had
none of the validation the research path had, so it could be fed data a backtest
would have rejected — including the still-forming bar.
**FILES** `data/historical.py`
**REGRESSION RISK** Startup is marginally slower when limits exceed 1000.

**CHANGE** Rewrote `main.py`: `lifespan` instead of the deprecated
`on_event("startup")`, tracked tasks cancelled on shutdown, strategy built from
`config.STRATEGY`, paper trader constructed with the configured costs and limits,
signal timeframe from config, and **trading halts while the price feed is stale**.
**WHY** Background tasks were created with no handle and could not be shut down.
The signal timeframe, strategy, and costs were hard-coded. A stale feed was
traded on as though the price were live.
**FILES** `main.py`
**TESTS** covered indirectly; verified by a live boot (below)
**REGRESSION RISK** The paper trader singleton is now replaced at startup, so
anything holding a module-level reference from before startup sees the old
instance. `main._trading_loop` re-reads it each tick.

**CHANGE** Removed the remaining hard-coded `{"5m","15m","4h"}` timeframe checks
from both route modules; added `GET /api/config` and `GET /health`; `/status`
reports feed age and staleness; `/api/candles/{tf}` is vectorised.
**WHY** Four call sites silently fell back to `"15m"` for any unrecognised
timeframe, which on a 4h-only deployment meant serving an empty frame. The
candles endpoint rebuilt every record with `iterrows()` on every request.
**FILES** `api/routes.py`, `backtest/api/routes.py`
**RESULT** `/api/candles/15m` on a 4h deployment returns
`{"error":"tf must be one of ['4h']"}` instead of empty data.

**CHANGE** `requirements.txt`: added `pyarrow` and `matplotlib`; removed `ta`,
`plotly`, `kaleido`, `asyncio-throttle`. Test deps moved to
`requirements-dev.txt`.
**WHY** `pyarrow` and `matplotlib` were imported but undeclared — both failed at
runtime in Docker, and the live boot below reproduced
`chart build error: No module named 'matplotlib'`. The four removed packages are
imported nowhere (`plotly`/`kaleido` served `visualization/chart_generator.py`,
which is absent from the repository).
**FILES** `requirements.txt`, `requirements-dev.txt`

### Live verification — booted on 4h, no code change

`QT_TIMEFRAMES=4h QT_SIGNAL_TIMEFRAME=4h QT_CANDLE_LIMITS=4h:1200 QT_TP_PCT=2.87
QT_SL_PCT=3.83 QT_BIND_PORT=8123 python main.py`

* config echoed: `BTCUSDT | timeframes=4h | signal=4h | strategy=vol_expansion | tp=2.87% sl=3.83%`
* loaded 1199 4h bars, still-forming bar dropped
* live WebSocket price 77,610.56 with `price_age_sec: 0.0`, `stale: false`
* `/health` 200; `/api/candles/4h` 1199 bars; `/api/candles/15m` correctly 400
* startup replay produced 36 trades, **55.6% win rate**, +19.04 PnL,
  exits `{TP: 20, SL: 11, REVERSE: 5}`, fees 73.96 and slippage 36.98 accounted
* every trade carries `uid`, `signal_ts`, `regime`, `entry_slippage`, `exit_slippage`
* clean shutdown, all tasks cancelled

Only two errors in the log, both already-known items: the committed Telegram
token returns `401 Unauthorized` (so it is dead — still scrub it from history),
and matplotlib was missing (now declared).

### Experiment 7 — 4h, all four strategies

`research/compare.py --timeframe 4h --bars 15000` over 14,999 bars,
2019-10-27 → 2026-08-30 (2,500 days / 6.8 years).

**CHANGE** The stop grid is now derived from the data's own median ATR%, as
multiples of it (`stops_from_volatility`), with `--sl-values` to override.
**WHY** A fixed percentage grid is not comparable across timeframes: 1% is wide
on 15m and tight on 4h. Anchoring to median ATR% makes "1x ATR" mean the same
thing everywhere, which is what makes a 15m-vs-4h comparison a comparison.
**FILES** `research/compare.py`

Median ATR(14) on the 4h TRAIN span: 1.91% of price, giving stops of
1.91 / 3.83 / 5.74 / 7.65%.

**`vol_expansion` cleared the significance gate on TRAIN for the first time in
the project — 36 of 80 configurations.** Best cells:

| sl% | tp% | R:R | trades | win % | expectancy %/trade | t | PF | return % | maxDD % |
|---|---|---|---|---|---|---|---|---|---|
| 5.74 | 2.87 | 0.5 | 262 | **69.85** | +0.4701 | **2.12** | 1.307 | +23.29 | 6.18 |
| 3.83 | 2.87 | 0.75 | 270 | 63.70 | +0.4347 | **2.29** | 1.307 | +34.67 | 9.58 |
| 5.74 | 4.30 | 0.75 | 237 | 59.49 | +0.6123 | **2.11** | 1.304 | +27.83 | 6.24 |

**0 of 8 survived VALIDATION:**

| sl% | tp% | R:R | trades | win % | expectancy | t |
|---|---|---|---|---|---|---|
| 5.74 | 2.87 | 0.5 | 125 | 60.00 | −0.0051 | −0.02 |
| 3.83 | 2.87 | 0.75 | 139 | 56.83 | +0.1304 | 0.53 |
| 5.74 | 4.30 | 0.75 | 121 | 52.07 | +0.0748 | 0.21 |

Rejected, not promoted. The other three strategies produced 0/80 on TRAIN.

The likely explanation is regime dependence rather than pure noise: the 4h TRAIN
span covers 2019-2022, containing the 2020-21 bull run and the 2022 decline —
strongly trending. VALIDATION covers the chop that followed. A
volatility-expansion-plus-trend entry working in trends and failing in ranges is
a coherent story, and it is the first result in this project with both
significance on TRAIN and a mechanism. It is still not tradeable: an edge that
only exists in one regime needs a regime detector that is itself validated, which
is Phase 10 work, not a promotion.

---

## Phase 0 — Repository recovery

**CHANGE** Restored the working tree. The directory contained only a partial
`.git/objects` pack with no `HEAD`, refs, config, or checkout.
**WHY** Nothing was readable, so no audit was possible.
**FILES** — (git plumbing only: `git init`, `remote add`, `fetch`, `checkout -B main origin/main`)
**RESULT** At `9335b39`, 130 tracked files.
**REGRESSION RISK** None.

---

## Phase 1 — Signal correctness

**CHANGE** `analyse()` gained `last_bar_closed` (default `False`) and no longer
confirms a signal on the final row. The forming bar's read is returned separately
as `provisional`, plus `last_closed_ts`, `bar_count`, and a per-signal
`fill_known` flag.
**WHY** Binance REST returns the in-progress candle as the last row. The old code
generated signals from it, so a signal could appear mid-bar and vanish when the
bar closed — measured directly: the same bar read `BUY`/expansion mid-flight and
`HOLD`/compression once settled, and a previously recorded historical signal
disappeared (11 → 10).
**FILES** `agents/volatility_derivative.py`
**TESTS** `tests/test_signals.py` — `test_confirmed_signal_is_stable_across_bar_completion`,
`test_forming_bar_read_is_separate_and_labelled`,
`test_last_bar_closed_true_allows_the_final_bar_to_signal`
**RESULT** Confirmed signal and confirmed history are now identical whether the
final bar is mid-flight or settled.
**REGRESSION RISK** Callers that relied on the live bar signalling now see one
fewer signal until the bar closes. That is the intended behaviour change.

**CHANGE** Removed the hard-coded `signals_history[-50:]` cap; added
`max_signals=None` default.
**WHY** 2,500 bars produced 50 signals. `PaperTrader.replay` and every backtest
silently measured a truncated sample, which is why OVERVIEW.md's "1,000 candles"
claim could not be reproduced.
**FILES** `agents/volatility_derivative.py`
**TESTS** `tests/test_signals.py::test_signal_history_is_not_silently_capped`
**RESULT** 716 signals over 208 days instead of 50.
**REGRESSION RISK** API responses carrying `signals_history` are now larger.

**CHANGE** Vectorised `_sma`/`_rolling_max`/`_rolling_min` onto pandas; guarded
non-positive indicator lengths; interior NaNs now hold the previous EMA value.
**WHY** A single interior NaN turned every later EMA value into NaN.
`smooth_period=0` or a negative length wrote to negative indices.
**FILES** `agents/volatility_derivative.py`
**TESTS** `tests/test_indicators.py` (11 tests, values hand-computed),
`tests/test_signals.py::test_interior_nan_does_not_poison_the_whole_series`,
`test_non_positive_indicator_lengths_are_rejected_safely`
**RESULT** Identical output to the previous loops on valid input, verified
element-by-element against a naive reference.
**REGRESSION RISK** Low.

**CHANGE** Added `include_series` so callers can skip building chart series.
**WHY** The backtester rebuilt and discarded six full series on every bar.
**FILES** `agents/volatility_derivative.py`, `backtest/engine/backtester.py`
**TESTS** covered indirectly by `tests/test_no_lookahead.py`
**RESULT** Contributes to the 265× speedup below.
**REGRESSION RISK** None — default is `True`.

---

## Phase 2 — Execution realism

**CHANGE** `PositionManager.open_position` takes `tp_pct`/`sl_pct` and derives
levels from the **realised fill**; added `max_notional`, and it returns `None`
instead of silently sizing to zero.
**WHY** TP/SL were anchored to the signal bar's close, so slippage silently
changed the real risk:reward. And risk-based sizing had no cap: risking 1% of
$10,000 on a 0.25% stop is a $40,000 position — 4× leverage, never stated.
**FILES** `backtest/engine/position.py`, `backtest/engine/backtester.py`,
`backtest/config.py` (`max_leverage`, default `1.0`)
**TESTS** `tests/test_position.py` — `test_levels_are_anchored_to_the_fill_not_the_requested_price`,
`test_leverage_cap_limits_notional`, `test_uncapped_sizing_would_have_been_four_times_equity`,
`test_refuses_to_open_without_levels_or_with_zero_risk`
**RESULT** Peak notional/equity is now 1.001×, was ~4×. Configured R:R survives
slippage exactly.
**REGRESSION RISK** **Results are not comparable to any earlier run.** Capping
leverage at 1× changes every PnL figure. This is a correction, not a tuning
choice.

**CHANGE** WIN/LOSS is decided by net PnL after fees and slippage.
`close_reason` (TP/SL/REVERSE/END/MANUAL) records the mechanism separately.
**WHY** A target hit that nets negative after costs was reported as a win.
**FILES** `backtest/engine/position.py`, `agents/paper_trader.py`
**TESTS** `tests/test_position.py::test_win_loss_is_decided_after_costs_not_before`,
`tests/test_paper_trader.py::test_a_costed_target_hit_can_still_be_a_net_loss`
**RESULT** `win_rate_pct` now means "share of trades that made money".
**REGRESSION RISK** Win rate drops slightly versus the old definition.

**CHANGE** Documented and pinned the same-bar ambiguity policy: when a bar's
range contains both the stop and the target, the **stop** is taken.
**WHY** The behaviour was correct but undocumented and untested, so it could
have been "optimised" away. Taking the favourable fill is the easiest way to
manufacture a profitable backtest.
**FILES** `backtest/engine/position.py`
**TESTS** `tests/test_position.py::test_ambiguous_bar_resolves_against_the_trade`,
`tests/test_paper_trader.py::test_replay_resolves_an_ambiguous_bar_as_a_stop`
**RESULT** Pessimistic resolution for both directions, in backtest and replay.
**REGRESSION RISK** None.

**CHANGE** `fee_pct`/`slippage_pct` defaults changed `0.0` → `0.04`/`0.02`.
Added `entry_slippage`, `exit_slippage`, `notional`, `regime`, `signal_ts`,
`strategy` to `TradeRecord`.
**WHY** The class docstring claimed "realistic fee+slippage execution" while
defaulting to free trading. `regime` was missing, which silently disabled the
Monte Carlo regime model (see Phase 5).
**FILES** `backtest/config.py`, `backtest/engine/events.py`, `backtest/engine/position.py`
**TESTS** `tests/test_position.py::test_fees_are_charged_on_both_legs`,
`test_slippage_worsens_both_legs`
**RESULT** Costs are now on by default and attributable per trade.
**REGRESSION RISK** Any saved result produced with the old defaults is not
comparable.

---

## Phase 3 — Metrics

**CHANGE** Rewrote `backtest/metrics/calculator.py`.
**WHY** Six separate defects, each of which made a result look better or more
authoritative than the data supports:

| defect | old output | now |
|---|---|---|
| Sharpe on bar-level equity returns, annualised by √(4·24·252) | `27234.977` | daily-resampled returns × √365 |
| CAGR extrapolated from any sample length | `24898504292427.28%` | suppressed below 90 days, with a note |
| 252-day year for Sharpe, 365 for CAGR, same function | inconsistent | 365 throughout |
| `profit_factor` with no losses | `inf` → invalid JSON | `None` |
| accessor treated falsy values as missing | `pnl == 0.0` read as absent | explicit `None` check |
| no Sortino / exposure / turnover / avg drawdown / benchmark | absent | present |

**FILES** `backtest/metrics/calculator.py`, `backtest/engine/backtester.py`
**TESTS** `tests/test_metrics.py` (22 tests) — JSON round-trip, hand-reconciled
win rate / profit factor / expectancy, drawdown, streaks, exposure bounds,
`expectancy_pct` size-independence, t-stat, benchmark, degenerate-curve flag
**RESULT** No metric can emit `inf` or `NaN`. Added `expectancy_pct` (mean net
PnL as % of notional — sizing-independent, used as the search objective),
`expectancy_t_stat`, `sortino`, `avg_drawdown_pct`, `recovery_factor`,
`exposure_pct`, `turnover`, `total_slippage`, `payoff_ratio`, `loss_rate_pct`,
`exits_by_reason`, `sample_days`, `sample_is_significant`, `notes[]`, and a
buy & hold `benchmark` with `beats_buy_and_hold` / `excess_return_pct`.
**REGRESSION RISK** Dashboard code reading `profit_factor` or `calmar` must
handle `null`. Field names are otherwise preserved.

---

## Phase 4 — Backtest engine

**CHANGE** Added `signal_mode="precomputed"` (default): the strategy runs once
over the whole series and signals are indexed by bar. `"incremental"` retains the
per-bar reference path.
**WHY** The engine re-ran the full strategy on the entire history every bar,
which is O(n²) and made a parameter search impossible.
**FILES** `backtest/engine/backtester.py`
**TESTS** `tests/test_no_lookahead.py::test_precomputed_and_incremental_agree`
**RESULT** 1,000 bars: 5.07s → 0.02s (**265×**), byte-identical trades and PnL.
19,999 bars now run in 3.2s.
**REGRESSION RISK** Correct only while every indicator stays causal. The
equivalence test is the guard; a forward-looking indicator will fail it.

**CHANGE** Derived `_min_history` from the indicator periods instead of a
hard-coded `60`; added `trade_from_index` for warm-up-only bars.
**WHY** `60` was arbitrary and unrelated to `trend_period`.
**FILES** `backtest/engine/backtester.py`
**TESTS** `tests/test_no_lookahead.py::test_backtester_fills_on_the_bar_after_the_signal`
**REGRESSION RISK** Low.

**CHANGE** Rewrote `run_walk_forward`: `step_bars` forced ≥ `test_bars`, per-window
`warmup_bars`, equity compounds across windows, trades de-duplicated, real
metrics computed on the aggregate, and the docstring states plainly that it does
**not** refit parameters.
**WHY** `step_bars=150` against `test_bars=300` overlapped every window by half,
so trades inside overlaps were counted twice — roughly doubling `total_trades`
and `total_pnl`. Each window also started cold, suppressing its first ~60 bars of
signals. And despite the name, nothing was ever fitted on `train_bars`.
**FILES** `backtest/engine/backtester.py`, `backtest/config.py`
**TESTS** verified in-run: 64 windows, `windows_overlap=False`, 0 duplicate trades
**RESULT** 64 non-overlapping windows, aggregate −60.76%, 55 of 64 windows
negative.
**REGRESSION RISK** Walk-forward numbers are far worse than before because the
old ones were inflated by double counting.

**CHANGE** Force-close at `END` now updates the final equity-curve point.
**WHY** Equity was credited but the curve's last value still showed the
pre-close figure.
**FILES** `backtest/engine/backtester.py`
**REGRESSION RISK** None.

**CHANGE** Added `invert_signals` (research switch).
**WHY** To test whether the entry is anti-predictive rather than merely useless.
**FILES** `backtest/config.py`, `backtest/engine/backtester.py`
**RESULT** See Phase 7.
**REGRESSION RISK** None — defaults to `False`.

---

## Phase 5 — Data reliability

**CHANGE** Hardened `backtest/data/loader.py`: 6-hour cache TTL, `end_time` in the
cache key, duplicate timestamps dropped, OHLC bounds validated, non-positive and
NaN prices dropped, forming bar removed, gaps counted and reported (never
interpolated), 429/418/5xx backoff, timeframe whitelist, `DataQualityError`.
**WHY** The cache had no TTL and a key of `(symbol, tf, limit)` only, so every
backtest silently replayed `charts/backtest_cache/*.parquet` — data committed on
2026-04-09, five months stale, with no way to bust it from the API. There was no
de-duplication, no OHLC validation, and a 429 propagated straight out of a run.
**FILES** `backtest/data/loader.py`
**TESTS** `tests/test_data_loader.py` (27 tests)
**RESULT** 19,999 bars fetched clean: unique, sorted, 0 gaps, forming bar dropped.
**REGRESSION RISK** Backtests now hit the network when the cache is stale. Set
`use_cache=False` or accept the refetch.

**CHANGE** Restricted `load_csv`. Remote URLs require `QT_ALLOW_REMOTE_CSV=1`
and no longer follow redirects; local paths are confined to `QT_CSV_ROOT`.
**WHY** `load_csv` is reachable from an unauthenticated request body
(`data_source="csv"`), making it an SSRF primitive against cloud metadata and
internal services, and an arbitrary-file-read whose contents leaked through
pandas parse errors returned as `{"error": str(e)}`.
**FILES** `backtest/data/loader.py`
**TESTS** `tests/test_data_loader.py` — `test_remote_csv_is_refused_unless_explicitly_enabled`,
`test_local_csv_outside_the_allowed_root_is_refused`,
`test_traversal_out_of_the_allowed_root_is_refused`
**RESULT** Both vectors closed by default.
**REGRESSION RISK** Anyone using remote CSV must opt in.

---

## Phase 6 — Live trading path

**CHANGE** Rewrote `agents/paper_trader.py` to match the backtester's accounting:
fees and slippage on both legs, net-PnL-based WIN/LOSS, `close_reason`, per-trade
UUID, `signal_ts`, risk-based sizing with a leverage cap, running statistics, and
an append-only JSONL journal at `trades/YYYY-MM-DD/trades.jsonl`.
**WHY** Paper PnL was a raw price difference on one unit with no costs, no sizing,
and no equity — not comparable to any backtest. Nothing was persisted, so no
result could be audited after a restart.
**FILES** `agents/paper_trader.py`
**TESTS** `tests/test_paper_trader.py` (24 tests)
**RESULT** Paper and backtest accounting now agree.
**REGRESSION RISK** `Trade` gained fields and `id` is no longer the only
identifier. `api/routes.py` and `agents/telegram_notifier.py` verified working
against the new shape.

**CHANGE** De-duplication keys on the **signal bar**, never wall clock.
**WHY** The gap-fill branch called `on_signal(ts=int(time.time()))`, and
`on_signal` rejected `ts <= _last_sig_ts`. Candle timestamps are always in the
past, so one wall-clock signal permanently blocked every genuine crossover
afterwards. Reproduced and now pinned as a regression test.
**FILES** `agents/paper_trader.py`, `main.py`
**TESTS** `tests/test_paper_trader.py::test_signals_are_deduplicated_by_bar_not_wall_clock`
**REGRESSION RISK** Callers must pass a candle `signal_ts`.

**CHANGE** Removed the gap-fill re-entry branch from `main.py`.
**WHY** It opened a fresh trade every 10 seconds for as long as the regime
persisted — 6 ticks produced 6 trades in 60 seconds.
**FILES** `main.py`
**TESTS** `tests/test_paper_trader.py::test_no_reentry_churn_while_a_regime_persists`
**RESULT** One signal bar produces at most one trade.
**REGRESSION RISK** Fewer live trades. Intended.

**CHANGE** A gapped tick fills at the tick, not at the level. TP/SL for live
entries are anchored to the fill price. `except Exception: pass` replaced with
`logger.exception`; `asyncio.CancelledError` re-raised so shutdown works.
**WHY** The old engine always closed at exactly `t.tp`/`t.sl` however far price
had gapped, assuming a fill that may not have existed. Silent excepts hid loop
failures.
**FILES** `agents/paper_trader.py`, `main.py`
**TESTS** `tests/test_paper_trader.py::test_a_gapped_tick_fills_at_the_tick_not_at_the_level`
**REGRESSION RISK** Paper losses on gaps are now larger, and truer.

**CHANGE** Statistics are tracked on a running basis, independent of the trimmed
`closed_trades` list, which now exposes `history_shown` / `history_capped`.
**WHY** Stats were recomputed from a 200-entry list, so past 200 trades the
reported totals silently began excluding older ones.
**FILES** `agents/paper_trader.py`
**TESTS** `tests/test_paper_trader.py::test_statistics_survive_history_trimming`
**REGRESSION RISK** None.

---

## Phase 7 — Strategy research

**CHANGE** Added `research/baseline.py` (fixed 50/25/25 split report) and
`research/search.py` (staged grid search, TRAIN-fit → VALIDATION-screen →
TEST-once, with a `t ≥ 2` significance gate, survival-rate reporting, and the
full ranked grid written to disk).
**WHY** To make "better" a measurement rather than an assertion, and to make
overfitting visible instead of invisible.
**FILES** `research/baseline.py`, `research/search.py`, `research/__init__.py`
**RESULT** Three experiments, all negative — details below.
**REGRESSION RISK** None (new, additive).

### Experiment 1 — TP/SL geometry, 56 cells (`sl_pct` × R:R), TRAIN

**0 of 56 cells had positive expectancy.** The surface is negative everywhere,
−0.112% to −0.235% per trade, and flat: geometry is not the binding constraint.
0/12 of the TRAIN top-K survived VALIDATION.

The clearest single data point sits at `sl=0.8, tp=0.6` (R:R 0.75): **win rate
52.68%, expectancy −0.1358%** — against the default's 25.74% win rate and
−0.1293% expectancy. Doubling the win rate did not improve profitability at all.
That is the win-rate trap, measured rather than argued.

### Experiment 2 — Zero-cost geometry grid, 25 cells, TRAIN

Isolating signal quality from cost drag: expectancy is ≈0 everywhere (24 cells
between −0.123% and −0.002%, one at +0.005%), with **|t| < 1.6 in every cell**.
The entry carries no information. Adding the 0.12% round trip converts noise into
a reliable loss.

### Experiment 3 — Signal parameters, 216 combinations, TRAIN

Run at `sl=3.0 / tp=4.5`, where cost is only ~4% of one risk unit so any real
edge had room to show. **0 of 216 configurations cleared t ≥ 2.** 28 had positive
TRAIN expectancy, all with t between 0.30 and 0.83 — the profile of a large grid
finding noise. Survival rate 0.4.

The best TRAIN cell (`smooth=20, peak=28, avg=7, trend=100, use_ema=False`) went
TRAIN +1.95% → VALIDATION +1.88% → **TEST −5.91%**. **Rejected**, per the rule
that a change failing out of sample is rejected regardless of how good TRAIN and
VALIDATION looked.

### Experiment 4 — Signal inversion

Zero cost, inverted: expectancy +0.015% to +0.090%, **t between 0.19 and 1.31** —
the mirror image of noise, not an edge. With real costs, every inverted
configuration still loses (−0.02% to −0.10% per trade). The best inverted case
reaches a 54.98% win rate and still returns −20.94%.

**Conclusion.** The volatility-expansion entry has no exploitable edge on 15m
BTCUSDT in either direction. No TP/SL geometry, signal parameter set, or
inversion rescues it. Nothing was promoted to `main`; the shipped defaults are
unchanged.

---

## Test suite

`pytest.ini` plus 208 tests in `tests/`, all passing.

| file | tests | covers |
|---|---|---|
| `test_no_lookahead.py` | 4 | precomputed ≡ incremental, truncation invariance, next-bar-open fills |
| `test_signals.py` | 16 | repainting, truncation, degenerate input, NaN handling |
| `test_indicators.py` | 11 | legacy EMA/SMA/rolling against hand-computed values |
| `test_features.py` | 31 | feature-library causality (truncation invariance per feature), Wilder vs EMA, bounds |
| `test_strategies.py` | 57 | interface contract, exact port of the incumbent, closed-bar discipline, per-strategy filters, engine integration |
| `test_position.py` | 17 | sizing, leverage cap, fills, fees, slippage, ambiguity policy |
| `test_metrics.py` | 22 | JSON safety, definitions, annualisation, benchmark |
| `test_data_loader.py` | 27 | ordering, duplicates, OHLC validity, gaps, SSRF, cache |
| `test_paper_trader.py` | 24 | dedup watermark, re-entry churn, costs, journal, stats |
| `conftest.py` | — | synthetic OHLCV fixtures; no test needs the network |

---

## Baseline — measured, reproducible

`python -m research.baseline --bars 20000 --zero-cost`

| metric | TRAIN | VALIDATION | TEST | FULL |
|---|---|---|---|---|
| trades | 373 | 175 | 163 | 716 |
| win rate % | 25.74 | 19.43 | 28.22 | 24.86 |
| expectancy %/trade | −0.129 | −0.182 | −0.110 | −0.137 |
| t-stat | −6.72 | −7.16 | −3.69 | −10.01 |
| profit factor | 0.494 | 0.344 | 0.554 | 0.472 |
| return % | −38.45 | −27.41 | −16.48 | **−62.71** |
| max drawdown % | 39.03 | 27.64 | 16.85 | 63.11 |
| Sharpe | −13.93 | −16.54 | −9.19 | −13.22 |
| Sortino | −11.83 | −12.81 | −9.28 | −11.44 |
| exposure % | 10.45 | 11.90 | 24.98 | 14.57 |
| buy & hold return % | −1.13 | −17.05 | +23.92 | **+1.63** |

Zero fees and zero slippage, same runs: win rate 27.35%, expectancy −0.0175%,
profit factor 0.894, return −12.47%. It loses money even when trading is free.

**The strategy is currently bad.** It loses on all three splits independently, in
64 of 64 walk-forward windows aggregated (55 individually negative), and
underperforms buy & hold everywhere.

---

## Known-outstanding

Not addressed in these phases. Listed so none of it is mistaken for done.

**P0 — security**
- `POST /api/pine/execute` is unauthenticated remote code execution.
  `agents/pine_executor.py:1171` calls `exec(compile(...), ns)` with no
  `__builtins__` key, so Python injects the real builtins module. Verified:
  `__import__` reachable, arbitrary file read, no timeout, and the route is
  `async def` so a busy loop blocks the event loop. It is not a sandbox.
- `.env` with a live 46-character `TELEGRAM_BOT_TOKEN` is committed at `e6c22f9`
  on a public remote. Revoke via @BotFather; history removal alone is not enough.
  (`.gitignore` now excludes it; `git rm --cached .env` still needs running.)
- No authentication on any endpoint; `CORSMiddleware(allow_origins=["*"])`;
  uvicorn binds `0.0.0.0`. Any page the user visits can reach the API.
- Unbounded `limit` and `n_sims` in request bodies; no concurrency limit on
  backtest runs; the SSE path can exhaust the default thread pool.
- Container runs as root. CI pushes `latest` on every push to `main` with no
  lint, type check, test, or scan.

**P1 — correctness**
- `data/binance_ws.py:54` writes a 5-column dict into a 7-column DataFrame, so
  `trades` and `taker_buy_base` become NaN on every live candle. `get_price` and
  `get_candles` bypass the store's lock, and the REST refresh replaces the frame
  the WS handler mutates in place.
- `_connect_with_retry` catches only `ConnectionClosed`/`OSError`; anything else
  kills the price feed permanently. No gap backfill after reconnect, no
  stale-data detection despite `last_update_ts` being recorded.
- `agents/monte_carlo_engine.py` regime-switching method is a no-op: it read a
  `regime` key that `TradeRecord.to_dict()` did not emit, so all trades defaulted
  to `"expansion"` and the transition matrix collapsed to
  `{expansion: {expansion: 1.0}}`. `regime` is now emitted, but the engine has
  not been re-verified. Its fat-tail slippage is also dimensionally wrong
  (a per-BTC dollar figure subtracted from a total-dollar PnL) and hard-codes
  `typical_entry = 70_000.0`. Its `ruin_prob` measures terminal loss, not
  drawdown. Both Python double loops are O(n_sims × n_trades).
- `agents/pine_executor.py` uses EMA where TradingView's `ta.rsi`/`ta.atr` use
  Wilder's RMA, so pasted TradingView strategies produce different numbers.
  `_macd` replaces the NaN warm-up with `0.0`, corrupting the signal line.
- `api/routes.py:47` reads `terminal.html` without an encoding — mojibake on
  Windows (cp1252). `@app.on_event("startup")` is deprecated.
- `matplotlib` and `pyarrow` are imported but absent from `requirements.txt`, so
  Telegram charts and parquet caching fail at runtime in Docker. `ta`, `plotly`,
  and `kaleido` are declared but unused.
- `orchestrator/agent_orchestrator.py` and `visualization/chart_generator.py` are
  missing from the repo while their `.pyc` files are committed.
- `static/terminal.html` interpolates user-supplied Pine labels into `innerHTML`
  (self-XSS; no CSP).

**P2 — research**
- The entry needs replacing, not tuning. Phase 7 establishes that this signal has
  no edge; the next step is testing genuinely different entry logic against the
  same harness, not further parameter search on this one.
- No walk-forward *with* per-window refitting yet (`research.walkforward`
  referenced in the `run_walk_forward` docstring does not exist).
- Monte Carlo bootstraps absolute PnL, ignoring compounding and sizing.
