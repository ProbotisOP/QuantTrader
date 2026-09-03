"""
Application configuration.

Everything here is overridable by environment variable, because the previous
version hard-coded the symbol, the three timeframes, and the candle counts as
dataclass defaults — so trading 4h instead of 15m meant editing source.

Only secrets come from the environment by necessity; the rest is here so a
deployment can be described by its env without a code change.

Validation happens at construction. A bad timeframe or a negative risk figure
should fail at startup with a clear message, not silently produce a system that
trades wrong.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# Timeframes Binance serves, mapped to their length in seconds. Also the
# allowlist: anything outside this is rejected rather than passed through to the
# exchange and failing later.
TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1_800,
    "1h": 3_600, "2h": 7_200, "4h": 14_400, "6h": 21_600,
    "12h": 43_200, "1d": 86_400,
}

# Binance caps a single klines request at 1000 bars.
MAX_KLINES_PER_REQUEST = 1000


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None or v == "" else v


def _env_float(name: str, default: float) -> float:
    raw = _env(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    # ── Market data ───────────────────────────────────────────────────────────
    BINANCE_WS_BASE:   str = "wss://stream.binance.com:9443/ws"
    BINANCE_REST_BASE: str = "https://api.binance.com/api/v3"

    SYMBOL: str = "BTCUSDT"
    # Timeframes to load and stream, in ascending order.
    #
    # Default is 4h only. The 0.12% round-trip cost is ~48% of a 0.25% risk unit
    # on 15m but only ~3% of a 3.83% stop on 4h, and 4h is the only span where
    # any configuration has cleared a t >= 2 significance gate on TRAIN. See
    # CHANGELOG Phase 9, Experiment 7.
    TIMEFRAMES: tuple[str, ...] = ("4h",)
    # The timeframe the strategy actually trades. Must be in TIMEFRAMES.
    SIGNAL_TIMEFRAME: str = "4h"
    # Bars to keep per timeframe. Anything above 1000 needs paged fetching.
    CANDLE_LIMITS: dict[str, int] = field(default_factory=lambda: {"4h": 1200})

    # ── Strategy ──────────────────────────────────────────────────────────────
    STRATEGY: str = "vol_expansion"

    # ── Execution and risk ────────────────────────────────────────────────────
    INITIAL_CAPITAL:    float = 10_000.0
    RISK_PER_TRADE_PCT: float = 1.0
    MAX_LEVERAGE:       float = 1.0
    FEE_PCT:            float = 0.04
    SLIPPAGE_PCT:       float = 0.02
    # Scaled to 4h: median ATR(14) on 4h BTCUSDT is ~1.91% of price, so this is
    # a 2x-ATR stop with the target at half the stop. On 15m these are far too
    # wide — use QT_SL_PCT / QT_TP_PCT when overriding the timeframe.
    TP_PCT:             float = 2.87
    SL_PCT:             float = 3.83
    MAX_HOLDING_BARS:   int = 0

    # -- Barrier geometry and the statistical gate -----------------------------
    # A fixed percent bracket asserts that volatility is constant. It is not, so
    # "sigma" places the stop at SL_SIGMA Yang-Zhang sigmas of the current
    # regime and the target at TARGET_RR times that distance, in log space.
    # "fixed" keeps the legacy TP_PCT/SL_PCT bracket for comparison.
    BARRIER_MODE:       str = "sigma"
    SL_SIGMA:           float = 1.5
    TARGET_RR:          float = 1.5
    SIGMA_LENGTH:       int = 20
    # The default answer is no. With this on, a signal is only filled if the
    # *lower* confidence bound of its measured hit rate clears the breakeven its
    # own geometry and fee schedule imply. Turning it off restores the previous
    # behaviour, which took every signal and measured nothing.
    REQUIRE_POSITIVE_EV: bool = True
    # How many configurations were searched to arrive at the geometry above.
    # Charged against the measured t-statistic, so a grid-search winner has to
    # clear the ceiling a coin flip reaches after the same number of attempts.
    EDGE_TRIALS:        int = 1

    # ── Runtime ───────────────────────────────────────────────────────────────
    PAPER_TRADING:     bool = True
    LOOP_INTERVAL_SEC: int = 10
    REFRESH_INTERVAL_SEC: int = 60
    # A feed quiet for longer than this is treated as stale rather than trusted.
    STALE_FEED_SEC:    int = 120
    LOG_LEVEL:         str = "INFO"
    BIND_HOST:         str = "127.0.0.1"
    BIND_PORT:         int = 8080
    JOURNAL_TRADES:    bool = True

    # ── Pine execution ────────────────────────────────────────────────────────
    # POST /api/pine/execute compiles and runs a user-supplied program. The
    # sandbox in ``agents/pine_sandbox.py`` contains what that program can do;
    # this token decides who may ask for it at all. Empty means the process
    # generates an ephemeral one at startup, which the bundled terminal fetches
    # over loopback — enough for a laptop, refused outright once BIND_HOST is
    # not loopback, because a published port with a guessable-by-nobody token
    # nobody set is exactly how F2 in AUDIT.md became reachable. Set
    # QT_PINE_API_TOKEN explicitly for any non-loopback deployment.
    PINE_API_TOKEN:     str = ""
    # Wall-clock budget for one Pine program, seconds.
    PINE_TIMEOUT_SEC: float = 5.0
    # Origins allowed to read API responses in a browser. The terminal is served
    # from the same origin as the API, so it needs none of these; the list exists
    # for a separate front-end during development. It is deliberately not "*":
    # with a wildcard, any page the operator visits can read every response from
    # 127.0.0.1:8080, including the Pine token.
    CORS_ORIGINS: tuple[str, ...] = ()

    @property
    def SYMBOL_LOWER(self) -> str:
        return self.SYMBOL.lower()

    def seconds(self, tf: str) -> int:
        return TIMEFRAME_SECONDS[tf]

    def limit_for(self, tf: str) -> int:
        return int(self.CANDLE_LIMITS.get(tf, 1000))

    # Backwards-compatible aliases. The old module exposed these names and
    # several call sites still read them.
    @property
    def TF_ENTRY(self) -> str:
        return self.TIMEFRAMES[0]

    @property
    def TF_EXECUTION(self) -> str:
        return self.SIGNAL_TIMEFRAME

    @property
    def TF_TREND(self) -> str:
        return self.TIMEFRAMES[-1]

    def __post_init__(self) -> None:
        if not self.SYMBOL.isalnum():
            raise ValueError(f"SYMBOL must be alphanumeric, got {self.SYMBOL!r}")
        if not self.TIMEFRAMES:
            raise ValueError("TIMEFRAMES must not be empty")
        bad = [tf for tf in self.TIMEFRAMES if tf not in TIMEFRAME_SECONDS]
        if bad:
            raise ValueError(
                f"unsupported timeframe(s) {bad}; choose from "
                f"{sorted(TIMEFRAME_SECONDS, key=TIMEFRAME_SECONDS.get)}"
            )
        if self.SIGNAL_TIMEFRAME not in self.TIMEFRAMES:
            raise ValueError(
                f"SIGNAL_TIMEFRAME {self.SIGNAL_TIMEFRAME!r} must be one of "
                f"{list(self.TIMEFRAMES)}"
            )
        for name in ("RISK_PER_TRADE_PCT", "MAX_LEVERAGE", "TP_PCT", "SL_PCT"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("FEE_PCT", "SLIPPAGE_PCT"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")
        if self.BARRIER_MODE not in ("sigma", "fixed"):
            raise ValueError(
                f"BARRIER_MODE must be 'sigma' or 'fixed', got {self.BARRIER_MODE!r}"
            )
        for name in ("SL_SIGMA", "TARGET_RR"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.SIGMA_LENGTH < 2:
            raise ValueError("SIGMA_LENGTH must be at least 2")
        if self.EDGE_TRIALS < 1:
            raise ValueError("EDGE_TRIALS must be at least 1")
        if self.INITIAL_CAPITAL <= 0:
            raise ValueError("INITIAL_CAPITAL must be positive")
        missing = [tf for tf in self.TIMEFRAMES if tf not in self.CANDLE_LIMITS]
        if missing:
            raise ValueError(f"CANDLE_LIMITS is missing entries for {missing}")
        if self.PINE_TIMEOUT_SEC <= 0:
            raise ValueError("PINE_TIMEOUT_SEC must be positive")
        if self.PINE_API_TOKEN and len(self.PINE_API_TOKEN) < 16:
            # A short token is worse than none: it looks like protection while
            # being brute-forceable over a loopback socket in seconds.
            raise ValueError("PINE_API_TOKEN must be at least 16 characters")

    @property
    def BIND_IS_LOOPBACK(self) -> bool:
        """
        Whether the listening address is reachable only from this machine.

        Used to decide whether an ephemeral Pine token is acceptable. It is a
        defence-in-depth signal, not the security boundary — the token check runs
        either way.
        """
        return self.BIND_HOST in ("127.0.0.1", "::1", "localhost")

    @classmethod
    def from_env(cls) -> "Config":
        """
        Build from ``QT_*`` environment variables, falling back to the 4h
        defaults above.

        To run 15m instead — the original configuration — set all five:

            QT_TIMEFRAMES=5m,15m,4h
            QT_SIGNAL_TIMEFRAME=15m
            QT_CANDLE_LIMITS=5m:500,15m:1000,4h:1000
            QT_SL_PCT=0.25
            QT_TP_PCT=0.60

        The stop and target must be set together with the timeframe. A 3.83%
        stop on 15m bars is several times the typical bar range, and a 0.25% stop
        on 4h bars is inside the noise; either mismatch produces a system that
        runs cleanly and trades nonsense.
        """
        defaults = cls()
        tfs = tuple(
            t.strip()
            for t in _env("QT_TIMEFRAMES", ",".join(defaults.TIMEFRAMES)).split(",")
            if t.strip()
        )

        limits_raw = _env("QT_CANDLE_LIMITS", "")
        if limits_raw:
            limits = {}
            for part in limits_raw.split(","):
                tf, _, n = part.partition(":")
                if not tf.strip():
                    continue
                try:
                    limits[tf.strip()] = int(n)
                except ValueError as exc:
                    raise ValueError(
                        f"QT_CANDLE_LIMITS entry {part!r} must look like '4h:1200'"
                    ) from exc
        elif tfs == defaults.TIMEFRAMES:
            limits = dict(defaults.CANDLE_LIMITS)
        else:
            # Timeframes were overridden without limits: give every one the same
            # budget rather than silently leaving one unconfigured.
            default_limit = _env_int("QT_CANDLE_LIMIT", 1000)
            limits = {tf: default_limit for tf in tfs}

        if len(tfs) == 1:
            signal_default = tfs[0]
        elif defaults.SIGNAL_TIMEFRAME in tfs:
            signal_default = defaults.SIGNAL_TIMEFRAME
        else:
            # Middle timeframe by convention: fastest is usually for charting.
            signal_default = tfs[min(1, len(tfs) - 1)]

        return cls(
            SYMBOL=_env("QT_SYMBOL", defaults.SYMBOL).upper(),
            TIMEFRAMES=tfs,
            SIGNAL_TIMEFRAME=_env("QT_SIGNAL_TIMEFRAME", signal_default),
            CANDLE_LIMITS=limits,
            STRATEGY=_env("QT_STRATEGY", defaults.STRATEGY),
            INITIAL_CAPITAL=_env_float("QT_INITIAL_CAPITAL", defaults.INITIAL_CAPITAL),
            RISK_PER_TRADE_PCT=_env_float("QT_RISK_PER_TRADE_PCT",
                                          defaults.RISK_PER_TRADE_PCT),
            MAX_LEVERAGE=_env_float("QT_MAX_LEVERAGE", defaults.MAX_LEVERAGE),
            FEE_PCT=_env_float("QT_FEE_PCT", defaults.FEE_PCT),
            SLIPPAGE_PCT=_env_float("QT_SLIPPAGE_PCT", defaults.SLIPPAGE_PCT),
            TP_PCT=_env_float("QT_TP_PCT", defaults.TP_PCT),
            SL_PCT=_env_float("QT_SL_PCT", defaults.SL_PCT),
            BARRIER_MODE=_env("QT_BARRIER_MODE", defaults.BARRIER_MODE).lower(),
            SL_SIGMA=_env_float("QT_SL_SIGMA", defaults.SL_SIGMA),
            TARGET_RR=_env_float("QT_TARGET_RR", defaults.TARGET_RR),
            SIGMA_LENGTH=_env_int("QT_SIGMA_LENGTH", defaults.SIGMA_LENGTH),
            REQUIRE_POSITIVE_EV=_env_bool("QT_REQUIRE_POSITIVE_EV",
                                          defaults.REQUIRE_POSITIVE_EV),
            EDGE_TRIALS=_env_int("QT_EDGE_TRIALS", defaults.EDGE_TRIALS),
            MAX_HOLDING_BARS=_env_int("QT_MAX_HOLDING_BARS", defaults.MAX_HOLDING_BARS),
            PAPER_TRADING=_env_bool("QT_PAPER_TRADING", defaults.PAPER_TRADING),
            LOOP_INTERVAL_SEC=_env_int("QT_LOOP_INTERVAL_SEC",
                                       defaults.LOOP_INTERVAL_SEC),
            REFRESH_INTERVAL_SEC=_env_int("QT_REFRESH_INTERVAL_SEC",
                                          defaults.REFRESH_INTERVAL_SEC),
            STALE_FEED_SEC=_env_int("QT_STALE_FEED_SEC", defaults.STALE_FEED_SEC),
            LOG_LEVEL=_env("QT_LOG_LEVEL", defaults.LOG_LEVEL).upper(),
            BIND_HOST=_env("QT_BIND_HOST", defaults.BIND_HOST),
            BIND_PORT=_env_int("QT_BIND_PORT", defaults.BIND_PORT),
            JOURNAL_TRADES=_env_bool("QT_JOURNAL_TRADES", defaults.JOURNAL_TRADES),
            PINE_API_TOKEN=_env("QT_PINE_API_TOKEN", defaults.PINE_API_TOKEN).strip(),
            PINE_TIMEOUT_SEC=_env_float("QT_PINE_TIMEOUT_SEC",
                                        defaults.PINE_TIMEOUT_SEC),
            CORS_ORIGINS=tuple(
                o.strip() for o in _env("QT_CORS_ORIGINS", "").split(",") if o.strip()
            ),
        )

    def describe(self) -> str:
        return (
            f"{self.SYMBOL} | timeframes={','.join(self.TIMEFRAMES)} "
            f"| signal={self.SIGNAL_TIMEFRAME} | strategy={self.STRATEGY} "
            f"| barriers={self.BARRIER_MODE}"
            + (f"({self.SL_SIGMA:g}sigma@{self.TARGET_RR:g}:1) "
               if self.BARRIER_MODE == "sigma"
               else f"(tp={self.TP_PCT}% sl={self.SL_PCT}%) ")
            + f"| require_ev={self.REQUIRE_POSITIVE_EV} "
            f"| fee={self.FEE_PCT}% slip={self.SLIPPAGE_PCT}% "
            f"| risk={self.RISK_PER_TRADE_PCT}% lev<={self.MAX_LEVERAGE}x "
            f"| paper={self.PAPER_TRADING} "
            f"| pine_auth={'env' if self.PINE_API_TOKEN else 'ephemeral'}"
        )


config = Config.from_env()
