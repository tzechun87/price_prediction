"""Position Engine: turns a set of detected opportunities (plus current
holdings) into one concrete PositionDecision -- directional, hedged
(pair arb), temporal arb (cross-market lag), rotation (exit into
resolution), or no trade.
"""
from __future__ import annotations

from trading_system.models import (
    Asset,
    Opportunity,
    OpportunityKind,
    OrderLeg,
    OrderSide,
    PositionDecision,
    PositionDecisionKind,
)
from trading_system.state_engine.state import MarketView


class PositionEngine:
    def __init__(self, *, rotation_window_s: float = 30.0):
        self._rotation_window_s = rotation_window_s

    def _rotation_decision(
        self, asset: Asset, held_view: MarketView, opposite_view: MarketView, by_market: dict[str, list[Opportunity]]
    ) -> PositionDecision | None:
        held_pos = held_view.position
        if held_pos.size <= 0:
            return None
        opposing = [o for o in by_market.get(opposite_view.market.market_id, []) if o.edge > 0]
        if not opposing:
            return None
        best = max(opposing, key=lambda o: o.edge)
        exit_book = held_view.order_book
        exit_price = exit_book.best_bid.price if exit_book and exit_book.best_bid else held_pos.avg_price
        return PositionDecision(
            kind=PositionDecisionKind.ROTATION,
            asset=asset,
            legs=(
                # exit leg: no win_probability, so Risk/Execution treat it as
                # capital-freeing rather than Kelly/reservation-constrained
                OrderLeg(held_view.market.market_id, OrderSide.SELL, exit_price, held_pos.size),
                OrderLeg(
                    opposite_view.market.market_id,
                    OrderSide.BUY,
                    best.vwap_price,
                    min(best.size, held_pos.size),
                    win_probability=best.fair_probability or None,
                ),
            ),
            rationale=(
                f"rotating out of {held_view.market.side.value} position into "
                f"{opposite_view.market.side.value}, edge={best.edge:.4f}, "
                f"{held_view.time_remaining_s:.0f}s to resolution"
            ),
        )

    def decide(
        self,
        asset: Asset,
        opportunities: list[Opportunity],
        up_view: MarketView,
        down_view: MarketView,
    ) -> PositionDecision:
        by_market: dict[str, list[Opportunity]] = {}
        for opp in opportunities:
            by_market.setdefault(opp.market_id, []).append(opp)

        if up_view.time_remaining_s <= self._rotation_window_s:
            rotation = self._rotation_decision(asset, up_view, down_view, by_market) or self._rotation_decision(
                asset, down_view, up_view, by_market
            )
            if rotation:
                return rotation

        if not opportunities:
            return PositionDecision(PositionDecisionKind.NO_TRADE, asset, (), "no opportunities above threshold")

        best = max(opportunities, key=lambda o: o.edge)
        if best.kind == OpportunityKind.PAIR_ARBITRAGE:
            return PositionDecision(PositionDecisionKind.HEDGED, asset, best.legs, f"pair arb edge={best.edge:.4f}")
        leg = OrderLeg(best.market_id, best.side, best.vwap_price, best.size, win_probability=best.fair_probability or None)
        if best.kind == OpportunityKind.CROSS_MARKET_ANOMALY:
            return PositionDecision(
                PositionDecisionKind.TEMPORAL_ARB, asset, (leg,), f"cross-market lag edge={best.edge:.4f}: {best.details}"
            )
        return PositionDecision(
            PositionDecisionKind.DIRECTIONAL, asset, (leg,), f"directional edge={best.edge:.4f}: {best.details}"
        )
