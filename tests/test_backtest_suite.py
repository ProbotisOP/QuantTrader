"""
Compact offline verification suite for QuantTrader backtesting, confluence,
metrics, walk-forward, Monte Carlo, and persistent PaperTrader invariants.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.confluence_layer import compute_htf_trend_series, evaluate_confluence
from agents.monte_carlo_engine import run as mc_run
from agents.paper_trader import PaperTrader
from agents.volatility_derivative import compute_signals
from backtest.config import BacktestConfig
from backtest.data.feed import CandleFeed, df_to_candles
from backtest.engine.backtester import Backtester, run_walk_forward
from backtest.metrics.calculator import compute_metrics


def _synthetic_ohlcv(n: int = 1200, freq: str = "15min", seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq=freq, tz="UTC")
    # Piecewise trending regimes with realistic volatility clustering
    regime_drift = np.where((np.arange(n) // 300) % 2 == 0, 0.0005, -0.0004)
    vol = 0.002 + 0.004 * (np.sin(np.arange(n) / 35.0) ** 2)
    rets = regime_drift + rng.normal(0.0, vol)
    close = 70_000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = np.abs(rng.normal(0.0, vol * 0.7)) * close
    high = np.maximum(open_, close) + wick
    low = np.maximum(1.0, np.minimum(open_, close) - wick)
    volume = rng.uniform(50.0, 400.0, size=n)
    tbr = np.clip(0.5 + np.sign(close - open_) * rng.uniform(0.02, 0.15, size=n), 0.05, 0.95)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "taker_buy_base": volume * tbr,
        },
        index=idx,
    )


def test_strict_causality() -> None:
    df15 = _synthetic_ohlcv(400, "15min", seed=11)
    df4h = _synthetic_ohlcv(120, "4h", seed=12)
    ts = [int(t.timestamp()) for t in df15.index]
    full = compute_signals(df15["close"].values, df15["open"].values, ts, df15["high"].values, df15["low"].values)
    for cut in (100, 220, 399):
        sub = df15.iloc[: cut + 1]
        part = compute_signals(sub["close"].values, sub["open"].values, ts[: cut + 1], sub["high"].values, sub["low"].values)
        assert (cut in full["signals_by_bar"]) == (cut in part["signals_by_bar"])
        if not np.isnan(full["atr"][cut]):
            assert abs(full["atr"][cut] - part["atr"][cut]) < 1e-12

    full_htf = compute_htf_trend_series(df4h, df15.index, htf_seconds=14400)
    cut_t = df15.index[250]
    past_4h = df4h[df4h.index + pd.Timedelta(hours=4) <= cut_t]
    part_htf = compute_htf_trend_series(past_4h, df15.index[:251], htf_seconds=14400)
    assert int(full_htf[250]) == int(part_htf[250])


def test_backtester_sizing_metrics_and_wf() -> None:
    df15 = _synthetic_ohlcv(1200, "15min", seed=21)
    df4h = df15.resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    candles = df_to_candles(df15)

    cfg = BacktestConfig(
        timeframe="15m",
        fee_pct=0.04,
        slippage_pct=0.02,
        max_leverage=1.0,
        risk_per_trade_pct=1.0,
        use_atr_stops=True,
        use_htf_filter=True,
        use_conviction_sizing=True,
        cooldown_bars=4,
        max_daily_loss_pct=2.0,
    )
    res = Backtester(cfg).run(CandleFeed(candles), htf_df=df4h)
    m = res.metrics
    assert abs(m["final_equity"] - (cfg.initial_capital + m["total_pnl"])) < 1.0
    assert m["benchmark_return_pct"] is not None and m["alpha_vs_bh_pct"] is not None
    assert "sortino" in m
    for t in res.trades:
        eq_before = t["equity_at_close"] - t["pnl"]
        assert t["notional"] <= eq_before * 1.005 + 1.0
        assert (t["status"] == "WIN") == (t["pnl"] > 0)
    json.dumps({"metrics": m, "trades": res.trades}, allow_nan=False)

    # Edge-case metrics JSON safety (0 losses & blown equity)
    m0 = compute_metrics([{"status": "WIN", "pnl": 50.0, "entry_fee": 0.0, "exit_fee": 0.0}], 10000.0, [{"ts": 0, "equity": 10000.0}, {"ts": 86400 * 40, "equity": 10050.0}])
    assert m0["profit_factor"] is None
    mb = compute_metrics([{"status": "LOSS", "pnl": -10500.0, "entry_fee": 0.0, "exit_fee": 0.0}], 10000.0, [{"ts": 0, "equity": 10000.0}, {"ts": 86400 * 40, "equity": -500.0}])
    assert mb["cagr_pct"] == -100.0
    json.dumps({"m0": m0, "mb": mb}, allow_nan=False)

    # Walk-forward strictly ascending unique timestamps + full metrics
    wf_cfg = BacktestConfig(timeframe="15m", train_bars=500, test_bars=250, step_bars=200, max_leverage=1.0)
    wf = run_walk_forward(wf_cfg, candles, htf_df=df4h)
    ts_list = [c["t"] for c in wf.candles]
    assert len(ts_list) == len(set(ts_list))
    assert all(ts_list[i] < ts_list[i + 1] for i in range(len(ts_list) - 1))
    assert len(wf.walk_forward_windows) >= 2
    json.dumps({"metrics": wf.metrics, "windows": wf.walk_forward_windows}, allow_nan=False)

    # Monte Carlo JSON safety
    if len(res.trades) >= 5:
        mc = mc_run(res.trades, initial_capital=cfg.initial_capital, n_sims=500).to_dict()
        json.dumps(mc, allow_nan=False)


def test_confluence_and_persistent_paper_trader() -> None:
    allowed, mult, score = evaluate_confluence("BUY", htf_trend=-1, taker_buy_ratio=0.6, funding_rate=0.0, use_htf_filter=True)
    assert not allowed and mult == 0.0 and score == 0
    allowed2, mult2, score2 = evaluate_confluence("BUY", htf_trend=1, taker_buy_ratio=0.58, funding_rate=0.0, use_htf_filter=True, use_conviction_sizing=True)
    assert allowed2 and score2 == 3 and mult2 == 1.45

    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "state.json"
        jp = Path(tmp) / "journal.jsonl"
        pt = PaperTrader(state_path=sp, journal_path=jp)
        t1 = pt.on_signal("BUY", 70000.0, 71500.0, 69400.0, 1_700_000_000, conviction_score=3, size_mult=1.45, signal_price=69990.0)
        assert t1 is not None and t1.notional <= 10000.01

        pt2 = PaperTrader(state_path=sp, journal_path=jp)
        assert pt2.has_persisted_state() and pt2.open_trade is not None
        pt2.on_price(69300.0, ts=1_700_000_900)
        assert pt2.open_trade is None and len(pt2.get_journal()) == 1
        assert pt2.on_signal("BUY", 69500.0, 71000.0, 68900.0, 1_700_001_800) is None  # cooldown

        pt2.reset()
        assert not sp.exists() and not jp.exists() and pt2.equity == 10000.0


if __name__ == "__main__":
    test_strict_causality()
    test_backtester_sizing_metrics_and_wf()
    test_confluence_and_persistent_paper_trader()
    print("ALL TESTS PASSED")
