"""
Risk Management Agent
─────────────────────
Given:
  - Portfolio size
  - Risk %
  - Entry zone
  - Stop Loss level (structure-based)

Outputs:
  - Position size (USD + BTC qty)
  - SL / TP levels
  - Risk/Reward ratio
  - Max drawdown if stop hit
"""
from agents.base_agent import BaseAgent
from config import config


def calculate_position(
    portfolio_usd: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
) -> dict:
    """Core position sizing calculation."""
    risk_usd = portfolio_usd * risk_pct
    sl_distance = abs(entry_price - stop_loss)
    if sl_distance == 0:
        return {"error": "SL distance is zero"}

    position_size_btc = risk_usd / sl_distance
    position_size_usd = position_size_btc * entry_price
    leverage = position_size_usd / portfolio_usd

    return {
        "risk_usd": round(risk_usd, 2),
        "sl_distance_usd": round(sl_distance, 2),
        "sl_distance_pct": round(sl_distance / entry_price * 100, 3),
        "position_size_btc": round(position_size_btc, 6),
        "position_size_usd": round(position_size_usd, 2),
        "leverage": round(leverage, 2),
    }


def calculate_tp_levels(
    entry: float,
    stop_loss: float,
    direction: str,
    rr_targets: list = None,
) -> list:
    """
    Calculate TP1 and TP2 based on R:R multiples.
    direction: 'long' or 'short'
    rr_targets: e.g. [1.5, 2.5]
    """
    if rr_targets is None:
        rr_targets = [1.5, 2.5]

    sl_dist = abs(entry - stop_loss)
    tps = []
    for rr in rr_targets:
        if direction == "long":
            tp = entry + sl_dist * rr
        else:
            tp = entry - sl_dist * rr
        tps.append(round(tp, 2))
    return tps


class RiskManagementAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("risk", run_interval_sec=15)
        self.store = store

    async def analyze(self) -> dict:
        """
        Risk agent is called ON-DEMAND by the strategy agent.
        When running in loop mode, outputs current risk parameters.
        """
        structure_out = self.store.get_agent_output("structure") or {}
        current_price = self.store.get_price()

        if current_price == 0:
            return {"error": "no price data", "confidence": 0.0}

        # Get key levels from structure agent
        supports = structure_out.get("key_support", [])
        resistances = structure_out.get("key_resistance", [])

        sl_long = supports[0] if supports else current_price * 0.98
        sl_short = resistances[0] if resistances else current_price * 1.02

        long_pos = calculate_position(
            config.PORTFOLIO_SIZE_USD,
            config.RISK_PCT,
            current_price,
            sl_long,
        )
        short_pos = calculate_position(
            config.PORTFOLIO_SIZE_USD,
            config.RISK_PCT,
            current_price,
            sl_short,
        )

        long_tps = calculate_tp_levels(current_price, sl_long, "long")
        short_tps = calculate_tp_levels(current_price, sl_short, "short")

        long_rr = round(
            abs(long_tps[1] - current_price) / abs(current_price - sl_long), 2
        ) if sl_long != current_price else 0

        short_rr = round(
            abs(current_price - short_tps[1]) / abs(sl_short - current_price), 2
        ) if sl_short != current_price else 0

        return {
            "portfolio_size_usd": config.PORTFOLIO_SIZE_USD,
            "risk_pct": config.RISK_PCT,
            "current_price": current_price,
            "long_setup": {
                **long_pos,
                "stop_loss": round(sl_long, 2),
                "tp1": long_tps[0],
                "tp2": long_tps[1],
                "risk_reward": f"1:{long_rr}",
            },
            "short_setup": {
                **short_pos,
                "stop_loss": round(sl_short, 2),
                "tp1": short_tps[0],
                "tp2": short_tps[1],
                "risk_reward": f"1:{short_rr}",
            },
            "confidence": 0.9,
        }

    def get_trade_params(
        self,
        direction: str,
        entry_price: float,
        stop_loss: float,
    ) -> dict:
        """Called directly by strategy agent for a specific setup."""
        pos = calculate_position(
            config.PORTFOLIO_SIZE_USD,
            config.RISK_PCT,
            entry_price,
            stop_loss,
        )
        tps = calculate_tp_levels(entry_price, stop_loss, direction)
        sl_dist = abs(entry_price - stop_loss)
        rr = round(abs(tps[1] - entry_price) / sl_dist, 2) if sl_dist > 0 else 0

        return {
            **pos,
            "entry": round(entry_price, 2),
            "stop_loss": round(stop_loss, 2),
            "tp1": tps[0],
            "tp2": tps[1],
            "risk_reward": f"1:{rr}",
        }
