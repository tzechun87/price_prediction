"""Opportunity Engine: turns fair-value estimates + order-book state into
concrete, fee/slippage-adjusted trading opportunities:

- directional edge: fair value vs. the cost to actually fill against the book
- pair arbitrage: UP ask + DOWN ask summing to meaningfully less than $1
- cross-market anomaly: this asset's momentum diverging unusually far from
  its peers (by z-score, not a fixed magnitude), corroborating a directional
  edge that the book hasn't priced in yet

All three route through the same VWAP fill simulation and fee/slippage
accounting so opportunities are directly comparable to each other. Every
directional/anomaly opportunity also carries the realized vs. book-implied
volatility behind its edge -- the actual mechanism ("realized vol is below
what the book implies, so the side price already drifted toward is
underpriced") isn't a separate code path, it's what drives fair_probability
once the Pricing Engine prices off realized vol; this just makes that
mechanism inspectable instead of implicit in a single edge number.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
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
from trading_system.pricing_engine.pricing import implied_volatility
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


def _book_implied_volatility(view: MarketView, features: FeatureVector) -> Optional[float]:
    book = view.order_book
    if book is None or (book.best_bid is None and book.best_ask is None):
        return None
    if book.best_bid and book.best_ask:
        mid = (book.best_bid.price + book.best_ask.price) / 2
    else:
        mid = (book.best_bid or book.best_ask).price
    book_prob_up = mid if view.market.side == MarketSide.UP else 1 - mid
    return implied_volatility(features.spot_price, features.strike_price, features.time_remaining_s, book_prob_up)


@dataclass(frozen=True)
class _FillEdge:
    fair_p: float
    vwap: float
    filled: float
    fees: float
    slippage: float
    buffer: float
    edge: float


class OpportunityEngine:
    def __init__(self, opportunity_config: OpportunityConfig, fee_config: FeeConfig):
        self._config = opportunity_config
        self._fees = fee_config

    def _fees_and_buffer(self, notional_price: float) -> tuple[float, float]:
        fees = notional_price * self._fees.taker_fee_bps / 10_000
        buffer = notional_price * self._fees.safety_buffer_bps / 10_000
        return fees, buffer

    def _fill_edge(self, view: MarketView, fair_value: FairValue) -> Optional[_FillEdge]:
        """Fair value vs. the actual cost to fill `default_clip_size` against
        the live book -- the core edge calculation shared by directional and
        cross-market-anomaly opportunities."""
        book = view.order_book
        if book is None or not book.asks:
            return None
        fair_p = _fair_prob_for_side(fair_value, view.market.side)
        vwap, filled = simulate_vwap_fill(book.asks, self._config.default_clip_size)
        if filled <= 0:
            return None
        slippage = max(vwap - book.asks[0].price, 0.0)
        fees, buffer = self._fees_and_buffer(vwap)
        edge = fair_p - (vwap + fees + buffer)
        return _FillEdge(fair_p, vwap, filled, fees, slippage, buffer, edge)

    def find_directional(self, view: MarketView, fair_value: FairValue, features: FeatureVector) -> Optional[Opportunity]:
        fill_edge = self._fill_edge(view, fair_value)
        if fill_edge is None or fill_edge.edge < self._config.min_directional_edge:
            return None
        return Opportunity(
            opportunity_id=f"opp-{next(_id_counter)}",
            market_id=view.market.market_id,
            kind=OpportunityKind.DIRECTIONAL,
            edge=fill_edge.edge,
            side=OrderSide.BUY,
            size=fill_edge.filled,
            vwap_price=fill_edge.vwap,
            fees=fill_edge.fees,
            slippage=fill_edge.slippage,
            safety_buffer=fill_edge.buffer,
            details=f"fair_p={fill_edge.fair_p:.4f} vs cost={fill_edge.vwap + fill_edge.fees + fill_edge.buffer:.4f}",
            fair_probability=fill_edge.fair_p,
            realized_volatility=features.volatility,
            implied_volatility=_book_implied_volatility(view, features),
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
            # both legs pay out with near-certainty as a matched pair, so
            # there's no meaningful single-sided win_probability for Kelly
            # sizing -- leave it at the OrderLeg default of None
            legs=(
                OrderLeg(up_view.market.market_id, OrderSide.BUY, up_vwap, filled),
                OrderLeg(down_view.market.market_id, OrderSide.BUY, down_vwap, filled),
            ),
        )

    def find_cross_market_anomaly(self, view: MarketView, fair_value: FairValue, features: FeatureVector) -> Optional[Opportunity]:
        if abs(features.cross_market_zscore) < self._config.min_cross_market_zscore:
            return None
        # a positive spread means this asset is outperforming its peers'
        # momentum -- lean toward the UP market being underpriced, and vice
        # versa for the DOWN market
        favors_up = features.cross_market_spread > 0
        if (favors_up and view.market.side != MarketSide.UP) or (not favors_up and view.market.side != MarketSide.DOWN):
            return None

        fill_edge = self._fill_edge(view, fair_value)
        reduced_threshold = self._config.min_directional_edge * self._config.cross_market_edge_discount
        if fill_edge is None or fill_edge.edge < reduced_threshold:
            return None
        return Opportunity(
            opportunity_id=f"opp-{next(_id_counter)}",
            market_id=view.market.market_id,
            kind=OpportunityKind.CROSS_MARKET_ANOMALY,
            edge=fill_edge.edge,
            side=OrderSide.BUY,
            size=fill_edge.filled,
            vwap_price=fill_edge.vwap,
            fees=fill_edge.fees,
            slippage=fill_edge.slippage,
            safety_buffer=fill_edge.buffer,
            details=f"cross_market_zscore={features.cross_market_zscore:.2f}, spread={features.cross_market_spread:.4f}",
            fair_probability=fill_edge.fair_p,
            realized_volatility=features.volatility,
            implied_volatility=_book_implied_volatility(view, features),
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
            directional = self.find_directional(view, fair_value, features)
            if directional:
                opportunities.append(directional)
            anomaly = self.find_cross_market_anomaly(view, fair_value, features)
            if anomaly:
                opportunities.append(anomaly)
        pair_arb = self.find_pair_arbitrage(up_view, down_view)
        if pair_arb:
            opportunities.append(pair_arb)
        return opportunities
