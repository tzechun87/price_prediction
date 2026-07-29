"""Risk Engine: the last gate before execution. Enforces market limits,
asset limits, inventory limits, drawdown, data health, and a rough
cross-asset correlation cap, plus a manual/automatic kill switch.

Approves, rejects, or scales down a PositionDecision -- it never rewrites
the *kind* of decision, only whether/how much of it may proceed.
"""
from __future__ import annotations

from trading_system.config import RiskConfig
from trading_system.data_gateway.gateway import DataGateway
from trading_system.models import Asset, OrderLeg, OrderSide, PositionDecision, PositionDecisionKind, RiskDecision
from trading_system.state_engine.state import StateEngine


def fractional_kelly_size(win_probability: float, entry_price: float, kelly_fraction: float = 0.25) -> float:
    """Bankroll fraction to risk on a single binary bet, per the Kelly
    criterion, scaled down by `kelly_fraction` to reduce sensitivity to any
    one probability estimate being wrong."""
    if not 0 < entry_price < 1:
        raise ValueError("Entry price must be between 0 and 1")

    loss_probability = 1 - win_probability
    net_odds = (1 - entry_price) / entry_price
    full_kelly = (net_odds * win_probability - loss_probability) / net_odds
    fractional_size = full_kelly * kelly_fraction
    return max(fractional_size, 0.0)


class RiskEngine:
    def __init__(self, config: RiskConfig, starting_collateral: float):
        self._config = config
        self._starting_collateral = starting_collateral
        self._kill_switch = False
        self._kill_reason = ""

    @property
    def kill_switch_engaged(self) -> bool:
        return self._kill_switch

    def trip_kill_switch(self, reason: str) -> None:
        self._kill_switch = True
        self._kill_reason = reason

    def reset_kill_switch(self) -> None:
        self._kill_switch = False
        self._kill_reason = ""

    def _kelly_scale(self, leg: OrderLeg, available_collateral: float) -> float:
        """1.0 if this leg has no Kelly-relevant win probability (exits,
        hedge legs); otherwise the scale factor implied by capping the
        leg's notional at its Kelly-fraction of available collateral."""
        if leg.win_probability is None or not 0 < leg.reference_price < 1:
            return 1.0
        bankroll_fraction = fractional_kelly_size(leg.win_probability, leg.reference_price, self._config.kelly_fraction)
        kelly_cap = bankroll_fraction * available_collateral
        leg_notional = leg.reference_price * leg.size
        return min(kelly_cap / leg_notional, 1.0) if leg_notional > 0 else 1.0

    def evaluate(self, decision: PositionDecision, state: StateEngine, gateway: DataGateway) -> RiskDecision:
        if decision.kind == PositionDecisionKind.NO_TRADE:
            return RiskDecision(True, "no-op")

        if self._kill_switch:
            return RiskDecision(False, f"kill switch engaged: {self._kill_reason}", 0.0)

        drawdown = -state.realized_pnl
        if drawdown >= self._starting_collateral * self._config.max_drawdown_pct:
            self.trip_kill_switch(f"drawdown {drawdown:.2f} exceeded {self._config.max_drawdown_pct:.0%} limit")
            return RiskDecision(False, self._kill_reason, 0.0)

        if not gateway.is_data_healthy():
            return RiskDecision(False, "data health check failed: stale or disconnected feed", 0.0)

        buy_legs = [leg for leg in decision.legs if leg.side == OrderSide.BUY]
        if not buy_legs:
            # exit-only (e.g. the SELL half of a rotation) frees up risk
            # budget rather than consuming it
            return RiskDecision(True, "exit-only decision, no new capital at risk")

        total_notional = sum(leg.reference_price * leg.size for leg in buy_legs)
        if total_notional <= 0:
            return RiskDecision(False, "zero-size proposal", 0.0)

        scale = 1.0
        for leg in buy_legs:
            existing = state.positions.get(leg.market_id)
            existing_notional = abs(existing.size * existing.avg_price) if existing else 0.0
            leg_notional = leg.reference_price * leg.size
            room = max(self._config.max_size_per_market - existing_notional, 0.0)
            if leg_notional > 0:
                scale = min(scale, room / leg_notional)
            scale = min(scale, self._kelly_scale(leg, state.available_collateral))

        existing_asset_exposure = state.total_exposure_by_asset(decision.asset)
        room = max(self._config.max_exposure_per_asset - existing_asset_exposure, 0.0)
        scale = min(scale, room / total_notional)

        total_exposure_all = sum(state.total_exposure_by_asset(a) for a in Asset)
        room = max(self._config.max_correlated_exposure - total_exposure_all, 0.0)
        scale = min(scale, room / total_notional)

        open_market_ids = {mid for mid, pos in state.positions.items() if pos.size != 0}
        new_market_ids = {leg.market_id for leg in buy_legs} - open_market_ids
        if len(open_market_ids) + len(new_market_ids) > self._config.max_open_markets:
            return RiskDecision(False, "max open markets reached", 0.0)

        scale = min(scale, state.available_collateral / total_notional)
        scale = max(min(scale, 1.0), 0.0)

        if scale <= 0.0:
            return RiskDecision(False, "no remaining risk capacity", 0.0)
        return RiskDecision(True, f"approved with size_scale={scale:.3f}", scale)
