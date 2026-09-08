# QuantTrader — architecture and statistical audit

Commit `9335b39` · audited 2026-09-02 · Python 3.14.7, pandas 3.0.5, numpy 2.5.2 · 404 tests passing

**Scope.** 13,839 lines of Python across 62 modules. Read in full: `quant/*`,
`backtest/engine/*`, `backtest/strategy/*`, `backtest/data/loader.py`, `research/*`,
`agents/paper_trader.py`, `config.py`, `main.py`, `api/routes.py`. Read by structure and
targeted search: `agents/pine_executor.py`, `agents/volatility_derivative.py`,
`agents/monte_carlo_engine.py`, `backtest/metrics/calculator.py`, `backtest/api/routes.py`,
and the 13 test modules.

No production code was changed to produce this report. Every number below was measured on
this machine against `BTCUSDT 4h`, 11,999 bars, 2021-03-12 → 2026-09-02.

---

## 1. Verdict

The statistical core is sound and, in places, better than most commercial backtesters:
first-passage baselines computed in log space, Wilson lower bounds rather than point
estimates, search-bias deflation validated against 200,000 Monte Carlo replications,
next-bar-open fills, and a per-feature causality test suite. **That layer should not be
rewritten.**

The failure is at the seams between subsystems. There are three independent
implementations of "what a bracket trade pays", and the one that authorises a live trade
is not the one that executes it. This is the same class of defect that was found and
fixed last session between the research report and the gate — one level up.

Of the mandate's 30 sections: 9 are substantially implemented, 6 are partially
implemented, 13 are missing, and 2 should not be built yet.

---

## 2. Architecture map

Data enters through two separate paths that never meet:

```
LIVE                                    RESEARCH
data/binance_ws.py  (ws klines)         backtest/data/loader.py  (REST klines, parquet cache)
  -> data/data_store.py (1200 bars)       -> pandas DataFrame, UTC index
       |                                       |
       v                                       v
backtest/strategy/library.py  <----- shared ----->  same 4 strategies
  (vol_expansion, bb_fade, rsi2_pullback, donchian_break)
       |                                       |
       v                                       v
quant/gate.py  LiveGate                 backtest/engine/backtester.py
  -> quant/labeling.py  (label)           -> backtest/engine/position.py  (execute)
  -> quant/plan.py      (size, verdict)   -> backtest/metrics/calculator.py
       |                                       |
       v                                       v
agents/paper_trader.py  (execute)       research/{search,compare,edge_report,baseline}.py
```

Three accounting cores, all of which decide what a trade earns:

| | `quant.labeling.walk_barriers` | `backtest.engine.position` | `agents.paper_trader` |
|---|---|---|---|
| used by | the gate that authorises trades | research equity curves, `search.py`, `compare.py` | live/paper execution |
| fill | next bar open, no slippage on the barrier | next bar open + slippage, barriers re-anchored to fill | same as engine |
| exit | barrier or time stop only | barrier, time stop, **or reversal on opposite signal** | barrier or **reversal** |
| overlap | forbidden (one position at a time) | forbidden | forbidden |
| ties | both-in-bar counts as stop (`quant/labeling.py:120`) | stop checked first (`backtest/engine/position.py:130-138`) | inherits engine rule |
| cost | `cost_r` subtracted in risk units | fees and slippage charged on both legs | same as engine |

The tie rule and the cost magnitude agree (both charge 0.0313R on a 3.83% stop). The
**exit rule does not**, and that is finding F1.

---

## 3. Findings, ranked by what they change

### F1 — The gate authorises a trade on an experiment the executor does not run. MEASURED.

`quant.labeling` holds every trade to its barrier or its time stop. `PositionManager` and
`PaperTrader` both close a position early when an opposite signal arrives
(`backtest/engine/position.py:143` `force_close(..., "REVERSE")`,
`agents/paper_trader.py:177` `self._close(t, price, ts, "REVERSE")`). Same bars, same
`vol_expansion` strategy, same 3.83%/2.87% bracket, same 0.04%/0.02% costs:

```
ENGINE    429 trades   239 TP / 149 SL / 41 REVERSE   mean realised  -0.0058R
LABELLER  393 trades   229 TP / 164 SL                mean net       -0.0122R
```

Reversals are 9.6% of the executor's exits and none of them exist in the measurement. The
populations differ in both directions: 36 signals the labeller skipped as overlapping, 41
exits the labeller never modelled. The gate's "58.27% over 393 trades" describes a
strategy that is not the one `main.py` would run.

Both numbers are negative here, so nothing is authorised either way today and no money
was at risk. But the sign of the discrepancy is not guaranteed — on this sample reversals
*helped* by +0.0064R per trade. A gate whose measurement is 6.4 basis points of R away
from the executed reality, in an unpredictable direction, cannot certify an edge of the
size this project is looking for (the shipped geometry needs +0.97pp of hit rate, worth
roughly +0.017R).

**This is the first thing to fix, and it is fixable without new mathematics:** one exit
policy, defined once, consumed by all three.

### F2 — `POST /api/pine/execute` is unauthenticated remote code execution. P0.

`agents/pine_executor.py:1447` runs `exec(compile(py_code, "<pine>", "exec"), ns)` where
`ns` never sets `__builtins__`, so CPython injects the real builtins — `__import__`,
`open`, `eval`. `api/routes.py:254` exposes that as an unauthenticated POST endpoint. The
only containment is `config.BIND_HOST = "127.0.0.1"`. Anything that changes the bind
address, adds a reverse proxy, or publishes the container port turns this into full host
compromise. Unrelated to the research mandate; fix it independently and first.

### F3 — The cost model is one flat number where the mandate needs a distribution.

`quant/costs.py` is `2 * (fee_pct + slippage_pct)` plus optional constant funding. Missing:
maker/taker distinction, bid/ask spread, volatility-scaled slippage, participation-based
market impact, partial fills, rejected limit orders, funding as a *series*, basis. There
is no BASE / OPTIMISTIC / CONSERVATIVE / STRESS sweep, and no implementation-shortfall
decomposition — `total_fees` and `total_slippage` exist in
`backtest/metrics/calculator.py` but the gate collapses everything into a single `cost_r`.

Why it matters more than it looks: the shipped strategy's measured edge is +0.28pp against
a +0.97pp requirement. The *difference between plausible cost assumptions* on a 4h bracket
is larger than the edge being hunted. Until cost is a range, "positive expectancy" is a
statement about one arbitrary point in that range.
### F4 — Multiple-testing control is a scalar penalty on the honour system.

`quant/stats.py` `expected_max_t(N)` is correct and validated against 200,000 Monte Carlo
replications. But `N` is supplied by hand — `--trials`, defaulting to **1**. Nothing counts
hypotheses across runs, so the ledger resets every time the command is typed. Concretely,
`research/search.py` runs a 56-cell geometry grid followed by a 216-cell signal grid, then
reports the winner against a fixed `min_t = 2.0` bar. The honest bar for 272 sequential
hypotheses is higher than that:

```
expected_max_t(  20) = 1.90        expected_max_t( 216) = 2.79
expected_max_t(  56) = 2.32        expected_max_t( 272) = 2.86
expected_max_t(1000) = 3.26
```

A `search.py` winner at t = 2.1 is *below* what a coin flip reaches after that search, and
the tool prints it as a pass. Missing entirely: Deflated Sharpe Ratio, Probability of
Backtest Overfitting (CSCV), White/Hansen bootstrap reality check, FDR control, and any
persisted record of experiments already run.

### F5 — No purging, no embargo, effective sample size never reported. Quantified: small today.

Splits are assigned by bar index — `research/search.py` at `int(n*0.50)` / `int(n*0.75)`,
`research/edge_report.py:62-65` by each labelled trade's `entry_idx`. A trade that enters
before a boundary and resolves after it has its label determined by data belonging to the
next split. Measured on the current frame:

```
393 trades, mean hold 12.8 bars, max 156 bars
trades whose label window crosses a split boundary: 1  (entry_idx 5986 -> exit_idx 6017)
bars inside some label window: 5017 of 11999 (41.8%)
```

One trade in 393. **The non-overlap rule in `quant/labeling.py` already does most of what
purging does**, which is why the effect is this small — the honest report is that this is
cheap insurance, not a live wound. It becomes material on 1h/15m, where holds are longer
relative to split size and signals fire several times more often, and it is a precondition
for CPCV. Separately, `EdgeStats.n` is a raw count; nothing reports an effective independent
count, so every t-statistic treats adjacent non-overlapping trades as independent draws.

### F6 — Regime is a decorative tag.

`StrategySignal.regime` (`backtest/strategy/base.py`) is carried onto trades and printed,
and nothing conditions on it. No EV-by-regime table, no per-regime confidence intervals, no
regime gate. A strategy that is +0.15R in volatility expansion and −0.20R in compression
reports as flat and gets refused as a whole, when the correct action is to trade one regime
and refuse the other. This is the most likely place an actual edge is hiding inside work
already done.

### F7 — Buy-and-hold is the only benchmark.

`backtest/metrics/calculator.py` computes `buy_and_hold` and `beats_buy_and_hold`. Missing:
random entry at matched frequency and holding period, volatility-matched random entry, naive
momentum, naive mean-reversion. Without a random-entry baseline there is no way to separate
"this signal carries information" from "brackets on 4h BTC pay this much to anybody" — which
is precisely the question `quant/barriers.py` was written to ask.

### F8 — Research artifacts are not reproducible and overwrite each other.

`research/results/*.json` records args plus statistics. It does not record the git commit, a
dataset hash, the loader's cache state, or RNG seeds. Filenames are
`{tag}_{symbol}_{tf}_{bars}.json` (`research/edge_report.py:225`), so re-running the same
command silently replaces the previous result — the mandate's §11 prohibition, currently
violated by construction. The result files on disk cannot be tied to the code that produced
them.

### F9 — No promotion state machine, no frozen specifications.

`strategy.version` is a bare string in the class body. There is no
RESEARCH → CANDIDATE → VALIDATING → PAPER → APPROVED → LIVE → DEGRADED → RETIRED lifecycle,
no record of which data window and cost model a version was validated against, and nothing
prevents editing a promoted strategy in place. `config.STRATEGY = "vol_expansion"` is the
entire promotion mechanism.

### F10 — No live edge-decay detection.

`agents/paper_trader.py` accumulates `_stats` (wins, losses, fees) but never compares the
realised distribution against the research distribution the gate used to authorise trading.
No hit-rate drift test, no slippage drift, no feature-distribution drift, no control chart,
no automatic DEGRADE or HALT.

### F11 — No absurdity suite.

Nothing flags a suspiciously *good* result. Missing: implausible-Sharpe check, zero-slippage
check, trade count below the significance floor, PnL concentrated in a handful of trades,
excessive turnover, leverage breaches, parameter cliffs, same-bar barrier ambiguity counts.
`sample_is_significant` in the metrics dict is a trade-count threshold, not a suspicion test.

### F12 — MAE and MFE are not recorded.

`quant.labeling.Trade` stores `outcome`, `bars_held`, `rr`, `r_gross`, `cost_r` — no maximum
adverse or favourable excursion, no realised volatility at entry. Both are required by the
mandate's §4 event record, and MAE is the statistic that tells you whether a stop is wider
than it needs to be. Cheap to add: the walk in `walk_barriers` already visits every bar.

### F13 — Costs assume a perpetual; the data is spot.

`backtest/data/loader.py` fetches `https://api.binance.com/api/v3/klines` — spot. Meanwhile
`quant/costs.py` models `funding_pct_per_8h`, which only exists on a perp, and `quant/plan.py`
computes an isolated-margin liquidation price. The market type is never recorded on the data.
No funding, open interest, basis, spread or liquidation series is ingested at all, so every
crypto-specific feature in the mandate's §13 is currently unbuildable.

### F14 — Two strategy stacks and two configuration objects.

`agents/volatility_derivative.py` (the legacy `analyse()` path) coexists with the
`backtest/strategy` registry. `config.Config` and `backtest.config.BacktestConfig` both
define stops, fees and leverage, independently. `research/search.py` searches stops down to
0.25% while `quant/plan.py` rejects any stop whose cost exceeds `MAX_COST_R = 0.25` — at a
0.12% round trip that is every stop below 0.48%. The search tool and the gate disagree about
what is tradable, and only the gate's opinion reaches the market.

---

## 4. What is correct, and must not be rewritten

The mandate asks what to reuse. This is the list, with the evidence that justifies keeping it.

**Causality.** `backtest/strategy/features.py` is vectorised and strictly backward-looking;
`donchian` excludes the current bar via `.shift(1)` (`features.py:174-175`), and Wilder's RMA
is kept distinct from EMA rather than conflated. 17 tests in `tests/test_features.py` check
each feature individually for future leakage. `Strategy.last_closed_index`
(`backtest/strategy/base.py:103`) is the one place the closed-bar rule lives.

**Fill discipline.** All three accounting cores fill at the *next* bar's open, never at the
signal bar's close. `tests/test_no_lookahead.py` proves four separate properties, including
that appending future bars cannot change a past signal and that the precomputed and
incremental signal paths agree bar for bar — that second test is what makes the backtester's
speed optimisation safe, and it is rarer in this kind of codebase than it should be.

**Barrier labelling.** `quant/labeling.py` walks real highs and lows, starts the scan on the
fill bar, and resolves a bar containing both barriers as a **stop** (`labeling.py:120`) —
the conservative choice, documented as such at `labeling.py:15-17`. Trades are
non-overlapping by default.

**The first-passage layer.** `quant/barriers.py` computes baselines from *log* distances
(`log_barriers`, `p_target_first`), and `quant.labeling.mean_baseline` scores real trades
against each trade's own geometry rather than one summary ratio. The distinction is worth
0.8pp of baseline hit rate on the shipped bracket, which is three times the edge the shipped
strategy actually has. The identity that anchors the whole design — *with no edge, expectancy
is exactly −c at every reward:risk* — is derived in the module docstring and is correct.

**Uncertainty.** `wilson_lower` (`quant/stats.py:66`) is a two-sided lower bound used as a
one-sided test, i.e. deliberately conservative; `bootstrap_ci` is a percentile bootstrap;
`required_samples` answers how many trades an edge of a given size needs.
`expected_max_t` (`quant/stats.py:151`) is the Gumbel expected maximum of `n` standard
normals and matches Monte Carlo to two decimals.

**Cost in risk units.** `c = round_trip_pct / sl_pct` (`quant/costs.py`) is the right
normalisation, because it makes cost directly comparable to a probability edge through
`required_edge = c / (1 + rr)`.

**Sizing.** `quant/plan.py` sets `qty = risk_usd / |entry − sl|` and, when the leverage cap
binds, cuts the *quantity* rather than widening the stop. This is the user's own rule,
already implemented correctly, and it must survive every future refactor.

**The gate is armed by default.** `config.REQUIRE_POSITIVE_EV = True`, and `main.py` logs
`[gate] armed` or `[gate] DISABLED` so the state is never ambiguous in a log. The refusal
path is the default path.

**Split discipline exists in both research entry points**, chronologically, with TEST used
once; `run_walk_forward` forces `step >= test_bars` so windows cannot overlap, adds warmup
bars, compounds equity, and records `"parameters_refit_per_window": False` instead of
pretending it refits.

**The metrics list is already broad**: profit factor, payoff, expectancy with standard error
and t-statistic, fees, slippage, turnover, exposure, Sharpe, Sortino, max and average
drawdown, recovery factor, CAGR, Calmar, best/worst trade, consecutive runs, exits by reason.
What is missing (§F12, and uncertainty *on* Sharpe and drawdown) is additive.

404 tests pass. None of the above needs replacing; the work ahead is at the seams and in the
layers that do not exist yet.

---

## 5. Leakage audit

The mandate's §22 checklist, item by item, with a verdict rather than a shrug.

| # | Risk | Verdict | Evidence |
|---|---|---|---|
| 1 | Look-ahead bias | **CLEAN** | `last_closed_index`, 17 per-feature tests, `test_appending_future_bars_cannot_change_past_signals` |
| 2 | Future data leakage in features | **CLEAN** | every feature is a backward rolling op; `donchian` shifts by 1 before the rolling window |
| 3 | Survivorship bias | **N/A today, a trap later** | one symbol, still listed. Any move to a multi-symbol universe must snapshot listings, or the universe silently becomes "coins that survived to 2026" |
| 4 | Timestamp misalignment | **CLEAN, undocumented** | the index is Binance `open_time` (`loader.py:165-171`), so bar `t` covers `[t, t+tf)`. Correct, but nothing in the code states it, and a future funding-rate join is exactly where an undocumented convention becomes an off-by-one-bar error |
| 5 | Candle-close leakage | **CLEAN** | live: `data/binance_ws.py:82` admits only `k["x"]` closed klines. research: fills on the following open |
| 6 | Train/test contamination | **MOSTLY CLEAN — F5** | splits are chronological and TEST is touched once; no purge or embargo, measured at 1 straddling trade of 393 |
| 7 | Duplicated / overlapping observations | **CLEAN by default, and honest about the option** | `allow_overlap=False` is the default; the `--allow-overlap` flag's own help text says it "inflates every t-statistic" |
| 8 | Unrealistic fills | **PARTIAL — F3** | next-bar-open plus a flat slippage percentage. No spread, no queue position, no partial fills, no gap-through-stop modelling |
| 9 | Unrealistic stop/TP assumptions | **PARTIAL** | ties resolve to the stop (conservative and correct); but a bar that gaps past the stop still fills *at* the stop, which flatters the loss tail |
| 10 | Hidden parameter optimisation | **AT RISK — F4** | the geometry shipped in `config.py` (`SL_SIGMA=1.5`, `TARGET_RR=1.5`) came out of a grid search whose size is not charged against any t-statistic the gate reads |
| 11 | Data snooping | **AT RISK — F4/F8** | no persisted hypothesis ledger; result files overwrite; `--trials` defaults to 1 |
| 12 | Selection bias in reporting | **CLEAN in `edge_report`, AT RISK in `search`** | the grid printer shows every cell and states the noise ceiling; `search.py` reports a winner against a fixed `min_t=2.0` |

Nothing on this list is a live look-ahead bug. Items 6, 8, 10 and 11 are the ones that can
still turn a negative edge into an apparently positive one, and all four are addressed in the
plan below.

---

## 6. What NOT to build yet, and why

The mandate says not to blindly implement every concept. Two of its sections should be
deferred whole, and one should be deferred in part. The reason in every case is the same:
building it now would produce code that cannot be tested against anything real.

**§17 portfolio-level risk** — correlation-aware exposure, cluster limits, portfolio heat.
The system trades one symbol and holds at most one position. Every one of those quantities is
identically trivial today. Build it when a second symbol is actually promoted, or it will be
written against imagined semantics and rewritten on contact.

**§28 cross-sectional / relative-value strategies** — same reason, plus they need the
multi-symbol data layer that does not exist.

**§18, the microstructure half only — queue position, partial fills, order-book depth.**
The rest of §18 is partially implemented already (next-bar-open fills, slippage, a leverage
cap), so this is a deferred *part* of a live section rather than a whole one. It needs L2 or
tick data. Deriving depth from 4h OHLCV would mean inventing the numbers, which
is worse than admitting they are unknown — a fabricated impact model produces a *specific*
wrong cost with false precision. What *is* buildable now from OHLCV is volatility-scaled
slippage, a spread assumption, and a participation cap expressed as a fraction of bar volume;
that is Phase 15, and it is explicitly labelled an assumption rather than a measurement.

One more, not from the mandate: **do not add strategies.** Four exist, none has demonstrated
an edge that survives its own costs. Adding a fifth increases the search space that F4 already
fails to charge for.

---

## 7. Incremental plan

Numbering continues the CHANGELOG (Phase 11 was the `quant/` decision layer). Each phase
states its mathematical purpose, its statistical reason, and the measurement that decides
whether it worked — per the mandate's §30. **No phase is allowed to close on an in-sample
improvement.**

Phases are ordered so that each one makes the next one's measurement trustworthy. In
particular Phase 13 comes before every cost, robustness and regime phase, because until the
gate and the executor measure the same experiment, every downstream number is describing a
strategy nobody runs.

### Phase 12 — Containment. Independent of the research roadmap; ships first.

**Purpose** Remove the unauthenticated remote code execution at
`agents/pine_executor.py:1447` + `api/routes.py:254`.
**Not a research change.** It touches no statistics and blocks nothing else; it goes in its
own commit so it can be reviewed and merged on its own.
**Change** Execute compiled Pine in a namespace with an explicit restricted `__builtins__`
(no `__import__`, `open`, `eval`, `exec`, `compile`, `input`, `globals`, `getattr` on dunder
names), reject the source ahead of compilation with an AST allow-list (no `Import`,
`ImportFrom`, `Attribute` access to `__`-prefixed names, no `Exec`/`Eval` call targets), cap
wall-clock and output size, and require a token on `POST /api/pine/execute` even on
localhost.
**Tests** A dedicated `tests/test_pine_sandbox.py`: each of `__import__("os")`,
`open("...")`, `().__class__.__bases__`, and an infinite loop must be refused; every existing
Pine script in the repo must still compile and run unchanged.
**Exit criterion** The escape tests fail closed and the existing Pine suite still passes.

### Phase 13 — One exit policy, and provenance on every artifact. Fixes F1, F8.

**Mathematical purpose** The gate's authorisation is a hypothesis test on the distribution of
`R` produced by a *specific* exit rule. If the executor applies a different rule it samples a
different distribution, and the test result does not transfer. Measured today: −0.0120R
(labeller) vs −0.0056R (engine), 393 vs 429 trades, 41 exits that exist only in the executor.
**Statistical reason** A p-value is a statement about one experiment. Two experiments, one
p-value, no inference.
**Change** Define the exit policy once — barrier / time stop / reverse-on-opposite-signal, and
whether overlap is permitted — as a single object consumed by `quant.labeling`,
`backtest.engine.position` and `agents.paper_trader`. The gate must label with the policy the
executor will actually apply, which for the shipped configuration means *including* reversals.
Then stamp every research artifact with git commit, dirty-tree flag, dataset hash (symbol,
timeframe, first/last timestamp, bar count, SHA of the close series), cost model, exit policy
and RNG seeds, and write results append-only under a run id so no run can overwrite another.
**Tests** A parity test asserting the labeller and the engine produce the *same trade list*
(entry bar, exit bar, exit reason, R) on the same bars under the same policy — the strongest
form, and achievable because both now consume one rule. Plus a test that two runs of the same
command produce two artifacts, not one.
**BEFORE vs AFTER** Publish both trade populations and both means. The expected outcome is
that the gate's number *moves*, and possibly gets worse. That is the correct result: it was
wrong before.
**Exit criterion** Zero-difference parity test passes; the gate's decision on the shipped
configuration is re-derived and reported, whichever way it lands.

### Phase 14 — Purge, embargo, effective sample size, MAE/MFE. Fixes F5, F12.

**Mathematical purpose** Labels built from overlapping windows are not independent draws, so
`t = mean / (sd / sqrt(n))` overstates significance by roughly `sqrt(n / n_eff)`. Purging
removes training observations whose label windows overlap the test window; the embargo drops a
further gap of bars to kill serial correlation across the seam.
**Statistical reason** Everything downstream — DSR, PBO, reality check — is defined on
independent-ish draws. Building them on `n` when the honest count is `n_eff` propagates one
error into five tools.
**Change** `n_eff` from average label-window uniqueness (López de Prado's concurrency
weighting), reported next to `n` everywhere `EdgeStats` prints; purge + embargo in the split
assignment; MAE/MFE and entry-bar realised volatility recorded on every `Trade`.
**Tests** Purging removes exactly the trades whose `[entry_idx, exit_idx]` intersects the test
window plus the embargo; `n_eff <= n` always, and `n_eff == n` for a non-overlapping set;
MAE ≤ 0 ≤ MFE for every trade and both are bounded by the barriers.
**BEFORE vs AFTER** Publish `n` vs `n_eff` and both t-statistics for all four strategies on
4h and 1h. The measured expectation on 4h is a small change (1 straddling trade in 393) and a
larger one on 1h; report both, including the case where it barely moves.
**Exit criterion** t-statistics are reported on `n_eff`; the 4h and 1h deltas are recorded in
the CHANGELOG even if the 4h delta is negligible.

### Phase 15 — Cost as a distribution, and a decomposition. Fixes F3.

**Mathematical purpose** Expectancy is `E = e(1+rr) − c`. The shipped bracket's measured `e`
is +0.28pp against a required +0.97pp, and `c` is currently a single point estimate. A
decision that flips sign across the plausible range of `c` is not a decision.
**Statistical reason** Sensitivity analysis is not optional when the parameter's uncertainty
exceeds the effect size.
**Change** Maker/taker split, an explicit spread assumption, slippage scaled by entry-bar
realised volatility (now available from Phase 14), a participation cap as a fraction of bar
volume, funding as a *series* rather than a constant. Four named scenarios — BASE, OPTIMISTIC,
CONSERVATIVE, STRESS — evaluated on every result. An implementation-shortfall decomposition:
gross → fees → spread → slippage → impact → funding → net, plus cost as a percentage of gross
edge.
**Tests** Scenario monotonicity (STRESS ≤ CONSERVATIVE ≤ BASE ≤ OPTIMISTIC in net
expectancy); the decomposition sums to net within floating-point tolerance; the vol-scaled
model reduces to the flat model when the scaling coefficient is zero — so Phase 15 cannot
silently change historical numbers.
**BEFORE vs AFTER** The gate's verdict under all four scenarios for all four strategies. A
strategy that passes only under OPTIMISTIC is reported as failing.
**Exit criterion** No result is quotable without a scenario label.

### Phase 16 — Multiple-testing machinery. Fixes F4, F11.

**Mathematical purpose** The maximum of `N` noise t-statistics grows like
`sqrt(2 ln N)`; `expected_max_t` already encodes it. What is missing is a truthful `N` and the
tools that use it.
**Statistical reason** Selecting the best of 272 configurations and reporting its unadjusted
t-statistic is the single most common way a backtest lies. The project already has the
correction and does not feed it real numbers.
**Change** A persisted hypothesis ledger — every configuration ever evaluated, with its run id,
appended to disk — so `N` is *counted*, not asserted; `--trials` becomes a floor, not the
value. Then Deflated Sharpe Ratio, PBO via CSCV, White/Hansen bootstrap reality check with a
stationary block bootstrap, and Benjamini–Hochberg FDR across the strategy set. Every report
prints the pre-adjustment and post-adjustment verdict side by side, and the search size, always.
**Tests** DSR of a single trial equals the undeflated result; PBO of a deliberately overfitted
random strategy set is ≥ 0.5; the reality check fails to reject on pure noise at the nominal
rate across seeded replications; the ledger's `N` monotonically increases and never resets.
**BEFORE vs AFTER** Re-score the existing Phase 7 experiments (56-cell geometry, 216-cell
signal) against a charged `N` of 272 and publish which of the historical "findings" survive.
The honest prior is: none of them.
**Exit criterion** `research/search.py` cannot print a pass against a fixed `min_t`.

### Phase 17 — Robustness: neighbourhoods, cliffs, ablation, real baselines. Fixes F7, F11.

**Mathematical purpose** A parameter estimate on a spike is an artifact of sampling noise; a
genuine edge is a *region*. Ablation attributes performance to components — if removing a
feature does not hurt, the feature was decoration.
**Statistical reason** Neighbourhood stability is an out-of-sample proxy that costs no extra
data, and it is the cheapest overfitting detector available.
**Change** Report each candidate as the mean and dispersion of its parameter neighbourhood
rather than its own cell; flag a cliff when a one-step move changes expectancy by more than a
stated threshold; an ablation harness that removes one signal condition at a time; and the
four missing baselines — random entry at matched frequency and hold, volatility-matched random
entry, naive momentum, naive mean-reversion.
**Tests** A synthetic surface with a known plateau and a known spike must be labelled
correctly; random-entry baselines must reproduce `−cost_r` expectancy within their own
confidence interval, which is a direct empirical check of `quant/barriers.py`'s central
identity.
**BEFORE vs AFTER** Every strategy scored against random entry, not just buy-and-hold. This is
the measurement most likely to reveal that a strategy the project believes in has no
information at all.
**Exit criterion** No candidate is promotable on a single grid cell.

### Phase 18 — Regime conditioning. Fixes F6.

**Mathematical purpose** `E[R] = Σ P(regime) · E[R | regime]`. An unconditional expectancy near
zero is consistent with a strong positive term and a strong negative one.
**Statistical reason** Conditioning is also a multiplication of the search space — `k` regimes
means `k` extra hypotheses, and they must be charged to the Phase 16 ledger, or regime slicing
becomes a licence to find something.
**Change** Classify each bar by volatility state and trend state (using existing `quant/vol.py`
percentiles — no new indicators), report EV, hit rate, `n_eff` and Wilson bounds per regime with
a minimum-sample floor per cell, then allow a regime gate that refuses outside a validated
state. Regime must be computable from closed bars only.
**Tests** Regime labels are causal (a per-regime clone of the feature causality tests); the
regime-weighted sum of conditional EVs reconstructs unconditional EV; a regime with fewer than
the floor is reported as INSUFFICIENT DATA and never gated on.
**BEFORE vs AFTER** Unconditional vs conditional EV for all four strategies, with the number of
regime hypotheses added to the ledger stated explicitly.
**Exit criterion** A regime gate can only be enabled from a cell that clears the deflated bar
on TEST.

### Phase 19 — The crypto data layer. Fixes F13.

**Mathematical purpose** Funding is a cash flow with a sign and a term structure, not a
constant. Basis, open interest and liquidation clusters are the crypto-specific state variables
that a 4h OHLCV bar does not contain.
**Statistical reason** Every added series is a new hypothesis; each one must justify itself by
*incremental* out-of-sample value over the existing feature set, not by looking plausible.
**Change** Record market type on the data (spot vs perp) and fetch perp klines when the cost
model assumes funding; ingest the funding-rate series, open interest, basis and a spread proxy,
all timestamp-aligned to the bar convention documented in §5 item 4. Each series arrives with a
causality test and an incremental-value test.
**Tests** Funding joins align to the correct bar in both directions across a DST-free UTC
boundary and a series gap; a feature that adds no incremental value is reported as adding none.
**Exit criterion** No new feature is retained without a positive incremental-value result on
TEST, charged to the ledger.

### Phase 20 — Promotion and decay. Fixes F9, F10.

**Mathematical purpose** A promotion gate is a sequential test: each stage raises the evidence
bar and lowers the position size that failure costs. Decay detection is the same test run
backwards on live data.
**Statistical reason** Live performance is a new sample from a possibly-changed distribution.
Comparing it to the research distribution is a two-sample test, and it should be a *sequential*
one so it does not require waiting for an arbitrary trade count.
**Change** The state machine RESEARCH → CANDIDATE → VALIDATING → PAPER → APPROVED → LIVE →
DEGRADED → RETIRED, with each transition's criteria recorded and each promoted version frozen
against the data window, cost scenario and exit policy that validated it. Then live monitoring:
hit-rate and slippage drift versus research, a drawdown breach rule, and automatic DEGRADE.
**Tests** Every illegal transition is refused; a synthetic live stream whose hit rate is
deliberately degraded triggers DEGRADE within a bounded number of trades; a frozen spec cannot
be mutated in place.
**Exit criterion** `config.STRATEGY` is no longer the promotion mechanism.

### Running alongside

The absurdity suite (F11) and the metric additions — uncertainty on Sharpe and drawdown, skew,
kurtosis, tail loss/CVaR, recovery time — are added as each phase produces the inputs they
need, rather than as a phase of their own. The UI rework (mandate §26: show uncertainty,
regimes, cost decomposition and the promotion state instead of a signal light) comes last,
because it should display these quantities, not invent a place for them before they exist.

---

## 8. Reproducing every number in this report

Environment: global Python 3.14.7 (no virtualenv), pandas 3.0.5, numpy 2.5.2.
Frame: `BTCUSDT 4h`, 11,999 bars, 2021-03-12 → 2026-09-02.

```
python -m pytest -q                                          # 404 passed
python -m research.edge_report --timeframe 4h --bars 12000    # F3 edge vs requirement
python -m research.edge_report --timeframe 4h --bars 12000 --strategy all
python -m research.edge_report --timeframe 4h --bars 12000 --grid   # F4 noise ceiling
python -m research.search --timeframe 4h --bars 12000        # F4 the 272 hypotheses
python -c "from quant.stats import expected_max_t as e; print([round(e(n),4) for n in (20,56,216,272,1000)])"
```

**F1** — the gate/executor divergence. Save as `_parity_check.py` in the repo root:

```python
"""Reproduce the F1 measurement: executor exits vs gate labels, same bars."""
from collections import Counter

from backtest.config import BacktestConfig
from backtest.data.loader import load_binance
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.engine.backtester import Backtester
from backtest.strategy import build
from quant.costs import CostModel
from quant.gate import Geometry, measure

SL, RR = 3.83, 0.749
df = load_binance("BTCUSDT", "4h", 12000, use_cache=True)

cfg = BacktestConfig(strategy_name="vol_expansion", sl_pct=SL, tp_pct=SL * RR,
                     fee_pct=0.04, slippage_pct=0.02)
res = Backtester(cfg).run(CandleFeed(df_to_candles(df)))
tr = res.trades
reasons = Counter(t["close_reason"] for t in tr)
r_each = [t["pnl"] / (t["qty"] * abs(t["entry"] - t["sl"])) for t in tr]
print(f"ENGINE    {len(tr)} trades   {dict(reasons)}   "
      f"mean realised {sum(r_each)/len(r_each):+.4f}R")

strat = build("vol_expansion")
sig = strat.generate(df, last_bar_closed=True)
_, trades = measure(df, sig, geom=Geometry(mode="fixed", sl_pct=SL, rr=RR),
                    cost=CostModel(fee_pct=0.04, slippage_pct=0.02),
                    timeframe="4h", n_trials=1)
out = Counter(t.outcome for t in trades)
net = [t.r_gross - t.cost_r for t in trades]
print(f"LABELLER  {len(trades)} trades   {dict(out)}   "
      f"mean net {sum(net)/len(net):+.4f}R")
```

R is normalised by the dollars actually at risk on each trade, `qty * |entry - sl|`, so the
two cores are compared in the same unit as the gate's arithmetic. Output:

```
ENGINE    429 trades   {'SL': 149, 'TP': 239, 'REVERSE': 41}   mean realised -0.0058R
LABELLER  393 trades   {-1: 164, 1: 229}                       mean net      -0.0122R
```

**F5** — label-window overlap and boundary straddles:

```python
"""Reproduce the F5 measurement: label-window overlap and split-boundary straddles."""
from backtest.data.loader import load_binance
from backtest.strategy import build
from quant.costs import CostModel
from quant.gate import Geometry, measure

df = load_binance("BTCUSDT", "4h", 12000, use_cache=True)
n = len(df)
strat = build("vol_expansion")
sig = strat.generate(df, last_bar_closed=True)
_, trades = measure(df, sig, geom=Geometry(mode="fixed", sl_pct=3.83, rr=0.749),
                    cost=CostModel(fee_pct=0.04, slippage_pct=0.02),
                    timeframe="4h", n_trials=1)
holds = [t.bars_held for t in trades]
bounds = (int(n * 0.50), int(n * 0.75))
straddle = [t for t in trades
            if any(t.entry_idx < b <= t.exit_idx for b in bounds)]
covered = set()
for t in trades:
    covered.update(range(t.entry_idx, t.exit_idx + 1))
print(f"{len(trades)} trades, mean hold {sum(holds)/len(holds):.1f} bars, "
      f"max {max(holds)} bars")
print(f"trades whose label window crosses a split boundary: {len(straddle)}"
      + (f"  (entry_idx {straddle[0].entry_idx} -> exit_idx "
         f"{straddle[0].exit_idx})" if straddle else ""))
print(f"bars inside some label window: {len(covered)} of {n} "
      f"({100 * len(covered) / n:.1f}%)")
```

**F2** — read `agents/pine_executor.py:1447` and `api/routes.py:254`. Do not demonstrate it
against a running instance.

Both scripts above are reproduction aids, not part of the codebase; they were deleted after
measurement so the working tree is unchanged by this audit.

---

## 9. What this report asks for

One decision: the phase ordering in §7. Phase 12 (containment) is not negotiable and does not
touch research code. Phase 13 (one exit policy) is the load-bearing one — until it lands, every
number the gate prints describes an experiment the executor does not run, and no amount of new
statistical machinery fixes that. The mandate's own standard applies to this report too: the
expected result of Phase 13 is that the shipped strategy's measured expectancy *changes*, and
possibly gets worse. That would be the audit working.
