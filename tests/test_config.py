"""
Configuration defaults, env overrides, and validation.

The defaults are a deliberate choice, not an accident of history, so they are
pinned here: shipping 15m defaults with a 0.25% stop against a 0.12% round-trip
cost is the configuration that lost 62.7% in the baseline.
"""
from __future__ import annotations

import importlib

import pytest

import config as config_module
from config import TIMEFRAME_SECONDS, Config


def _from_env(monkeypatch, **env) -> Config:
    """Build a Config with only the given QT_* vars set."""
    for key in list(vars(config_module).keys()):
        pass
    for key in [k for k in ("QT_SYMBOL", "QT_TIMEFRAMES", "QT_SIGNAL_TIMEFRAME",
                            "QT_CANDLE_LIMITS", "QT_CANDLE_LIMIT", "QT_STRATEGY",
                            "QT_SL_PCT", "QT_TP_PCT", "QT_FEE_PCT",
                            "QT_SLIPPAGE_PCT", "QT_MAX_LEVERAGE",
                            "QT_RISK_PER_TRADE_PCT", "QT_INITIAL_CAPITAL",
                            "QT_MAX_HOLDING_BARS", "QT_BIND_HOST", "QT_BIND_PORT",
                            "QT_PAPER_TRADING", "QT_LOG_LEVEL")]:
        monkeypatch.delenv(key, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    return Config.from_env()


# ── Defaults ──────────────────────────────────────────────────────────────────

def test_default_is_4h_end_to_end(monkeypatch):
    cfg = _from_env(monkeypatch)
    assert cfg.TIMEFRAMES == ("4h",)
    assert cfg.SIGNAL_TIMEFRAME == "4h"
    assert cfg.CANDLE_LIMITS == {"4h": 1200}
    assert cfg.SL_PCT == pytest.approx(3.83)
    assert cfg.TP_PCT == pytest.approx(2.87)
    assert cfg.STRATEGY == "vol_expansion"


def test_default_stop_is_wide_relative_to_the_round_trip_cost():
    """
    The 4h default exists because cost is ~3% of one risk unit there, against
    ~48% on the old 15m default. That ratio is the whole reason for the change.
    """
    cfg = Config()
    round_trip = 2 * (cfg.FEE_PCT + cfg.SLIPPAGE_PCT)
    assert round_trip / cfg.SL_PCT < 0.05


def test_defaults_bind_to_loopback_only():
    """There is no auth on any endpoint; the default must not be 0.0.0.0."""
    assert Config().BIND_HOST == "127.0.0.1"


def test_costs_default_to_a_real_taker_round_trip():
    cfg = Config()
    assert cfg.FEE_PCT > 0 and cfg.SLIPPAGE_PCT > 0
    assert cfg.MAX_LEVERAGE == pytest.approx(1.0)
    assert cfg.PAPER_TRADING is True


# ── The 15m recipe ────────────────────────────────────────────────────────────

def test_15m_recipe_from_env(monkeypatch):
    cfg = _from_env(
        monkeypatch,
        QT_TIMEFRAMES="5m,15m,4h",
        QT_SIGNAL_TIMEFRAME="15m",
        QT_CANDLE_LIMITS="5m:500,15m:1000,4h:1000",
        QT_SL_PCT="0.25",
        QT_TP_PCT="0.60",
    )
    assert cfg.TIMEFRAMES == ("5m", "15m", "4h")
    assert cfg.SIGNAL_TIMEFRAME == "15m"
    assert cfg.CANDLE_LIMITS == {"5m": 500, "15m": 1000, "4h": 1000}
    assert cfg.SL_PCT == pytest.approx(0.25)
    assert cfg.TP_PCT == pytest.approx(0.60)


def test_a_single_timeframe_becomes_the_signal_timeframe(monkeypatch):
    cfg = _from_env(monkeypatch, QT_TIMEFRAMES="1h", QT_CANDLE_LIMITS="1h:2000")
    assert cfg.SIGNAL_TIMEFRAME == "1h"


def test_overriding_timeframes_without_limits_still_configures_them_all(monkeypatch):
    cfg = _from_env(monkeypatch, QT_TIMEFRAMES="1h,4h", QT_SIGNAL_TIMEFRAME="4h")
    assert set(cfg.CANDLE_LIMITS) == {"1h", "4h"}
    assert all(v > 0 for v in cfg.CANDLE_LIMITS.values())


# ── Validation ────────────────────────────────────────────────────────────────

def test_unsupported_timeframe_is_rejected():
    with pytest.raises(ValueError, match="unsupported timeframe"):
        Config(TIMEFRAMES=("7m",), SIGNAL_TIMEFRAME="7m", CANDLE_LIMITS={"7m": 100})


def test_signal_timeframe_must_be_loaded():
    with pytest.raises(ValueError, match="SIGNAL_TIMEFRAME"):
        Config(TIMEFRAMES=("4h",), SIGNAL_TIMEFRAME="15m", CANDLE_LIMITS={"4h": 100})


def test_missing_candle_limit_is_rejected():
    with pytest.raises(ValueError, match="CANDLE_LIMITS"):
        Config(TIMEFRAMES=("1h", "4h"), SIGNAL_TIMEFRAME="4h",
               CANDLE_LIMITS={"4h": 100})


def test_empty_timeframes_is_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        Config(TIMEFRAMES=(), SIGNAL_TIMEFRAME="4h", CANDLE_LIMITS={})


@pytest.mark.parametrize("field,value", [
    ("RISK_PER_TRADE_PCT", 0.0), ("RISK_PER_TRADE_PCT", -1.0),
    ("MAX_LEVERAGE", 0.0), ("TP_PCT", 0.0), ("SL_PCT", -0.5),
    ("INITIAL_CAPITAL", 0.0),
])
def test_non_positive_numbers_are_rejected(field, value):
    with pytest.raises(ValueError):
        Config(**{field: value})


@pytest.mark.parametrize("field", ["FEE_PCT", "SLIPPAGE_PCT"])
def test_negative_costs_are_rejected(field):
    with pytest.raises(ValueError):
        Config(**{field: -0.01})


def test_zero_costs_are_allowed_for_contrast_runs():
    cfg = Config(FEE_PCT=0.0, SLIPPAGE_PCT=0.0)
    assert cfg.FEE_PCT == 0.0 and cfg.SLIPPAGE_PCT == 0.0


def test_bad_candle_limits_syntax_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="4h:1200"):
        _from_env(monkeypatch, QT_TIMEFRAMES="4h", QT_CANDLE_LIMITS="4h=1200")


def test_non_numeric_env_value_names_the_variable(monkeypatch):
    with pytest.raises(ValueError, match="QT_SL_PCT"):
        _from_env(monkeypatch, QT_SL_PCT="wide")


# ── Helpers ───────────────────────────────────────────────────────────────────

def test_seconds_and_limit_lookup():
    cfg = Config()
    assert cfg.seconds("4h") == 14_400
    assert cfg.limit_for("4h") == 1200
    assert cfg.limit_for("nonexistent") == 1000     # documented fallback


def test_legacy_timeframe_aliases_still_resolve():
    """api and agent code still reads TF_ENTRY / TF_EXECUTION / TF_TREND."""
    cfg = Config(TIMEFRAMES=("5m", "15m", "4h"), SIGNAL_TIMEFRAME="15m",
                 CANDLE_LIMITS={"5m": 500, "15m": 1000, "4h": 1000})
    assert cfg.TF_ENTRY == "5m"
    assert cfg.TF_EXECUTION == "15m"
    assert cfg.TF_TREND == "4h"


def test_symbol_lower_is_used_for_websocket_urls():
    assert Config(SYMBOL="ETHUSDT").SYMBOL_LOWER == "ethusdt"


def test_describe_names_the_timeframe_and_geometry():
    """describe() must name the geometry actually in force, not both of them."""
    d = Config().describe()
    for token in ("4h", "signal=4h", "vol_expansion", "barriers=sigma",
                  "1.5sigma@1.5:1", "require_ev=True"):
        assert token in d
    fixed = Config(BARRIER_MODE="fixed").describe()
    for token in ("barriers=fixed", "sl=3.83", "tp=2.87"):
        assert token in fixed
    assert "sigma@" not in fixed


def test_every_declared_timeframe_has_a_duration():
    for tf in Config().TIMEFRAMES:
        assert tf in TIMEFRAME_SECONDS
