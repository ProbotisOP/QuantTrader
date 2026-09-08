"""
Trading costs, in the three units a decision actually needs.

Every number here is a *percent*, matching ``config.FEE_PCT`` and
``config.SLIPPAGE_PCT`` — ``0.04`` means 0.04% of notional, not 4%. Getting this
wrong by 100x is the classic way a backtest turns profitable.

Why a module for something this small: cost is not a footnote in a short-horizon
system, it is the thing the edge has to clear. A 0.12% round trip against a
0.25% stop is 48% of one risk unit; against a 3.83% stop it is 3.1%. The same
strategy is unrunnable in the first case and viable in the second, and no amount
of signal tuning changes that arithmetic. So costs are expressed in *risk units*
(multiples of the stop distance) as well as in price percent, because risk units
are the only unit in which expectancy can be compared across geometries.
"""
from __future__ import annotations

from dataclasses import dataclass

FUNDING_INTERVAL_HOURS = 8.0   # Binance/Bybit perp funding cadence


@dataclass(frozen=True)
class CostModel:
    """
    Round-trip trading friction.

    Parameters
    ----------
    fee_pct
        Exchange fee per side, percent of notional. Binance USD-M taker is
        0.045% (0.04% here matches the project default and a small VIP/BNB
        discount). Use the *taker* rate unless the system genuinely rests limit
        orders and measures its fill rate — assuming maker fees you do not earn
        is the second classic way a backtest turns profitable.
    slippage_pct
        Price concession per side, percent. Applies to both entry and exit.
    funding_pct_per_8h
        Perpetual funding paid per 8-hour interval, percent of notional. Signed:
        positive means longs pay. Ignored when ``holding_hours`` is 0.
    """

    fee_pct: float = 0.04
    slippage_pct: float = 0.02
    funding_pct_per_8h: float = 0.0

    def __post_init__(self) -> None:
        for name in ("fee_pct", "slippage_pct"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")

    # ── price-percent terms ───────────────────────────────────────────────────

    def round_trip_pct(self, holding_hours: float = 0.0, side: str = "BUY") -> float:
        """
        Total friction for one complete trade, percent of price.

        Two fees and two slippages — entry and exit both cost. Funding is
        pro-rated over ``holding_hours`` and charged to longs when
        ``funding_pct_per_8h`` is positive, to shorts when it is negative, which
        is what the sign convention on a perp means.
        """
        friction = 2.0 * (self.fee_pct + self.slippage_pct)
        if holding_hours > 0 and self.funding_pct_per_8h:
            intervals = holding_hours / FUNDING_INTERVAL_HOURS
            carry = self.funding_pct_per_8h * intervals
            friction += carry if side.upper() == "BUY" else -carry
        return friction

    # ── risk-unit terms ───────────────────────────────────────────────────────

    def in_risk_units(self, sl_pct: float, holding_hours: float = 0.0,
                      side: str = "BUY") -> float:
        """
        Round-trip cost as a fraction of one risk unit (the stop distance).

        This is the ``c`` that appears in every expectancy formula in
        :mod:`quant.barriers`. ``sl_pct`` must be the stop distance in percent of
        the entry price.
        """
        if sl_pct <= 0:
            raise ValueError(f"sl_pct must be positive, got {sl_pct}")
        return self.round_trip_pct(holding_hours, side) / sl_pct

    # ── dollar terms ──────────────────────────────────────────────────────────

    def usd(self, notional: float, holding_hours: float = 0.0,
            side: str = "BUY") -> float:
        """Round-trip cost in quote currency for a given notional."""
        return notional * self.round_trip_pct(holding_hours, side) / 100.0

    def describe(self) -> str:
        return (f"fee={self.fee_pct}%/side slip={self.slippage_pct}%/side "
                f"funding={self.funding_pct_per_8h}%/8h "
                f"-> round trip {self.round_trip_pct():.3f}%")
