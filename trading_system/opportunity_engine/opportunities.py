"""Opportunity Engine: turns fair-value estimates + order-book state into
concrete, fee/slippage-adjusted trading opportunities:

- directional edge: fair value vs. the cost to actually fill against the book
- pair arbitrage: UP ask + DOWN ask summing to meaningfully less than $1
- cross-market anomaly: this asset's momentum diverging from its peers
  beyond what the book has already priced in

All three route through the same VWAP fill simulation and fee/slippage
accounting so opportunities are directly comparable to each other.
"""
from __future__ import annotations

import itertools
from typing import Optional, Sequence

from trading_system.config import FeeConfig, OpportunityConfig
from trading_system.models import (
    FairValue,
    FeatureVector,
    MarketSide,
    Opportunity,
    OpportunityKind,
    OrderBookLevel,
    OrderLeg,
    OrderSide,
)
from trading_system.state_engine.state import MarketView

_id_counter = itertools.count(1)


def simulate_vwap_fill(levels: Sequence[OrderBookLevel], size: float) -> tuple[float, float]:
    """Walk book levels (best price first) filling up to `size`. Returns
    (vwap_price, filled_size); filled_size < size when the book is thin."""
    remaining = size
    cost = 0.0
    filled = 0.0
    for level in levels:
        take = min(remaining, level.size)
        if take <= 0:
            continue
        cost += take * level.price
        filled += take
        remaining -= take
        if remaining <= 1e-9:
            break
    vwap = cost / filled if filled else 0.0
    return vwap, filled


def _fair_prob_for_side(fair_value: FairValue, side: MarketSide) -> float:
    return fair_value.p_up if side == MarketSide.UP else fair_value.p_down


class OpportunityEngine:
    def __init__(self, opportunity_config: OpportunityConfig, fee_config: FeeConfig):
        self._config = opportunity_config
        self._fees = fee_config

    def _fees_and_buffer(self, notional_price: float) -> tuple[float, float]:
        fees = notional_price * self._fees.taker_fee_bps / 10_000
        buffer = notional_price * self._fees.safety_buffer_bps / 10_000
        return fees, buffer

    def find_directional(self, view: MarketView, fair_value: FairValue) -> Optional[Opportunity]:
        book = view.order_book
        if book is None or not book.asks:
            return None
        fair_p = _fair_prob_for_side(fair_value, view.market.side)
        size = self._config.default_clip_size
        vwap, filled = simulate_vwap_fill(book.asks, size)
        if filled <= 0:
            return None

        best_ask = book.asks[0].price
        slippage = max(vwap - best_ask, 0.0)
        fees, buffer = self._fees_and_buffer(vwap)
        total_cost = vwap + fees + buffer
        edge = fair_p - total_cost
        if edge < self._config.min_directional_edge:
            return None
        return Opportunity(
            opportunity_id=f"opp-{next(_id_counter)}",
            market_id=view.market.market_id,
            kind=OpportunityKind.DIRECTIONAL,
            edge=edge,
            side=OrderSide.BUY,
            size=filled,
            vwap_price=vwap,
            fees=fees,
            slippage=slippage,
            safety_buffer=buffer,
            details=f"fair_p={fair_p:.4f} vs cost={total_cost:.4f}",
        )

    def find_pair_arbitrage(self, up_view: MarketView, down_view: MarketView) -> Optional[Opportunity]:
        up_book, down_book = up_view.order_book, down_view.order_book
        if up_book is None or down_book is None or not up_book.asks or not down_book.asks:
            return None
        size = self._config.default_clip_size
        up_vwap, up_filled = simulate_vwap_fill(up_book.asks, size)
        down_vwap, down_filled = simulate_vwap_fill(down_book.asks, size)
        filled = min(up_filled, down_filled)
        if filled <= 0:
            return None

        combined_cost = up_vwap + down_vwap
        fees, buffer = self._fees_and_buffer(combined_cost)
        edge = 1.0 - (combined_cost + fees + buffer)
        if edge < self._config.min_pair_arb_edge:
            return None
        slippage = max(up_vwap - up_book.asks[0].price, 0.0) + max(down_vwap - down_book.asks[0].price, 0.0)
        return Opportunity(
            opportunity_id=f"opp-{next(_id_counter)}",
            market_id=up_view.market.market_id,
            kind=OpportunityKind.PAIR_ARBITRAGE,
            edge=edge,
            side=OrderSide.BUY,
            size=filled,
            vwap_price=combined_cost,
            fees=fees,
            slippage=slippage,
            safety_buffer=buffer,
            details=f"buy both legs: UP@{up_vwap:.4f} + DOWN@{down_vwap:.4f}",
            legs=(
                OrderLeg(up_view.market.market_id, OrderSide.BUY, up_vwap, filled),
                OrderLeg(down_view.market.market_id, OrderSide.BUY, down_vwap, filled),
            ),
        )

    def find_cross_market_anomaly(self, view: MarketView, features: FeatureVector) -> Optional[Opportunity]:
        book = view.order_book
        if book is None or not book.asks or abs(features.cross_market_spread) < self._config.min_cross_market_anomaly:
            return None
        # a positive spread means this asset is outperforming its peers'
        # momentum -- lean toward the UP market being underpriced, and vice
        # versa for the DOWN market
        favors_up = features.cross_market_spread > 0
        if (favors_up and view.market.side != MarketSide.UP) or (not favors_up and view.market.side != MarketSide.DOWN):
            return None

        size = self._config.default_clip_size
        vwap, filled = simulate_vwap_fill(book.asks, size)
        if filled <= 0:
            return None
        fees, buffer = self._fees_and_buffer(vwap)
        edge = abs(features.cross_market_spread) - (fees + buffer) / max(vwap, 1e-6)
        if edge < self._config.min_cross_market_anomaly:
            return None
        slippage = max(vwap - book.asks[0].price, 0.0)
        return Opportunity(
            opportunity_id=f"opp-{next(_id_counter)}",
            market_id=view.market.market_id,
            kind=OpportunityKind.CROSS_MARKET_ANOMALY,
            edge=edge,
            side=OrderSide.BUY,
            size=filled,
            vwap_price=vwap,
            fees=fees,
            slippage=slippage,
            safety_buffer=buffer,
            details=f"cross_market_spread={features.cross_market_spread:.4f}",
        )

    def find_all(
        self,
        up_view: MarketView,
        down_view: MarketView,
        fair_value_up: FairValue,
        fair_value_down: FairValue,
        features_up: FeatureVector,
        features_down: FeatureVector,
    ) -> list[Opportunity]:
        opportunities = []
        for view, fair_value, features in (
            (up_view, fair_value_up, features_up),
            (down_view, fair_value_down, features_down),
        ):
            directional = self.find_directional(view, fair_value)
            if directional:
                opportunities.append(directional)
            anomaly = self.find_cross_market_anomaly(view, features)
            if anomaly:
                opportunities.append(anomaly)
        pair_arb = self.find_pair_arbitrage(up_view, down_view)
        if pair_arb:
            opportunities.append(pair_arb)
        return opportunities
