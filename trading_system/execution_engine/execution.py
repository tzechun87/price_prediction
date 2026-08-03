"""Execution Engine: turns an approved PositionDecision into orders against
the (simulated) exchange -- maker/taker selection, order slicing, a simple
cancel/replace loop for unfilled maker orders, partial-fill handling,
second-leg recovery when one side of a multi-leg decision fills and the
other doesn't, and an inventory-adjusted reservation price that caps how
aggressively the engine chases price when it's already heavily positioned
on that side.

There is no live exchange client here: fills are simulated by walking the
current order-book snapshot in the State Engine, exactly like the
Opportunity Engine's VWAP check, so the two layers agree on what a fill
should cost.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional

from trading_system.config import ExecutionConfig, FeeConfig
from trading_system.feature_engine.features import price_volatility
from trading_system.models import (
    Fill,
    Order,
    OrderBookLevel,
    OrderLeg,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionDecision,
    PositionDecisionKind,
    RiskDecision,
)
from trading_system.opportunity_engine.opportunities import simulate_vwap_fill
from trading_system.state_engine.state import MarketView, StateEngine

_order_id_counter = itertools.count(1)
_fill_id_counter = itertools.count(1)
_RESERVATION_VOLATILITY_WINDOW = 20


@dataclass
class ExecutionResult:
    orders: list[Order]
    fills: list[Fill]
    recovered: bool
    notes: str
    # fill_id -> edge captured (fair value at entry minus price paid, signed
    # so positive = good); only populated for fills whose leg carried a
    # win_probability. This is the validation metric that matters -- mean
    # edge captured across a few hundred fills, not win rate, which is
    # confounded by strike distance on a binary contract.
    fill_edges: dict[str, float] = field(default_factory=dict)


class ExecutionEngine:
    def __init__(self, config: ExecutionConfig, fee_config: FeeConfig):
        self._config = config
        self._fees = fee_config

    def _order_type_for(self, decision_kind: PositionDecisionKind, leg: OrderLeg) -> OrderType:
        if leg.side == OrderSide.SELL:
            return OrderType.TAKER  # always take liquidity to exit promptly
        if decision_kind in (PositionDecisionKind.TEMPORAL_ARB, PositionDecisionKind.ROTATION):
            return OrderType.TAKER  # time-sensitive, can't afford to rest
        return OrderType.MAKER

    def _reservation_price(self, leg: OrderLeg, view: Optional[MarketView]) -> Optional[float]:
        """Fair value adjusted for existing inventory: reservation = fair -
        position_size * risk_aversion * volatility^2 * time_remaining_fraction.
        A long position lowers the reservation price, which tightens the
        ceiling this engine is willing to pay on further buys of that side
        (and loosens the floor it'll accept to sell it down). Legs without a
        win_probability (exits, hedge legs) aren't inventory-gated at all.
        """
        if leg.win_probability is None or view is None:
            return None
        total_duration = (view.market.resolution_time - view.market.open_time).total_seconds()
        time_fraction_remaining = view.time_remaining_s / total_duration if total_duration > 0 else 0.0
        volatility = price_volatility(view.price_history, _RESERVATION_VOLATILITY_WINDOW)
        adjustment = view.position.size * self._config.risk_aversion * (volatility ** 2) * time_fraction_remaining
        reservation = leg.win_probability - adjustment
        return min(max(reservation, 0.001), 0.999)

    @staticmethod
    def _apply_price_limit(levels: tuple[OrderBookLevel, ...], side: OrderSide, price_limit: Optional[float]) -> list[OrderBookLevel]:
        if price_limit is None:
            return list(levels)
        if side == OrderSide.BUY:
            return [level for level in levels if level.price <= price_limit]
        return [level for level in levels if level.price >= price_limit]

    def _slice(self, size: float) -> list[float]:
        if size <= self._config.max_child_order_size:
            return [size] if size > 0 else []
        chunks, remaining = [], size
        while remaining > 1e-9:
            take = min(remaining, self._config.max_child_order_size)
            chunks.append(take)
            remaining -= take
        return chunks

    def _fill_child(
        self,
        state: StateEngine,
        market_id: str,
        side: OrderSide,
        order_type: OrderType,
        size: float,
        price_limit: Optional[float] = None,
    ) -> tuple[Order, list[Fill]]:
        order = Order(
            order_id=f"ord-{next(_order_id_counter)}",
            market_id=market_id,
            side=side,
            order_type=order_type,
            price=0.0,
            size=size,
            created_at=state.now,
        )
        state.record_order(order)

        book = state.order_books.get(market_id)
        if book is None:
            state.update_order_status(order.order_id, OrderStatus.REJECTED)
            return order, []

        levels = book.asks if side == OrderSide.BUY else book.bids
        if order_type == OrderType.MAKER:
            # a resting maker order only reaches the best level; no
            # queue-priority modeling in this scaffold, so anything beyond
            # top-of-book depth is left unfilled and cancel/replaced
            levels = levels[:1]
        levels = self._apply_price_limit(levels, side, price_limit)

        vwap, filled = simulate_vwap_fill(levels, size)
        if filled <= 0:
            state.update_order_status(order.order_id, OrderStatus.CANCELLED if order_type == OrderType.MAKER else OrderStatus.REJECTED)
            return order, []

        fee_bps = self._fees.maker_fee_bps if order_type == OrderType.MAKER else self._fees.taker_fee_bps
        fee = vwap * filled * fee_bps / 10_000
        fill = Fill(
            fill_id=f"fill-{next(_fill_id_counter)}",
            order_id=order.order_id,
            market_id=market_id,
            side=side,
            price=vwap,
            size=filled,
            fee=fee,
            timestamp=state.now,
        )
        state.record_fill(fill)
        order.price = vwap
        status = OrderStatus.FILLED if filled >= size - 1e-9 else OrderStatus.PARTIALLY_FILLED
        state.update_order_status(order.order_id, status, filled_size=filled)
        return order, [fill]

    def _execute_leg(
        self, state: StateEngine, decision_kind: PositionDecisionKind, leg: OrderLeg, scale: float
    ) -> tuple[list[Order], list[Fill], dict[str, float]]:
        size = leg.size * scale
        order_type = self._order_type_for(decision_kind, leg)
        # reservation price is computed once from inventory at the start of
        # the leg and held fixed for cancel/replace -- otherwise a taker
        # replacement could chase straight through the limit it was meant to
        # enforce
        price_limit = self._reservation_price(leg, state.get_market_view(leg.market_id))
        orders: list[Order] = []
        fills: list[Fill] = []
        for chunk in self._slice(size):
            order, chunk_fills = self._fill_child(state, leg.market_id, leg.side, order_type, chunk, price_limit)
            orders.append(order)
            fills.extend(chunk_fills)
            # cancel/replace: a maker child that rested at top-of-book and
            # didn't fully fill (zero or partial) has its unfilled remainder
            # immediately re-submitted as a taker order
            remainder = chunk - order.filled_size
            if order_type == OrderType.MAKER and remainder > 1e-9:
                replacement, replacement_fills = self._fill_child(
                    state, leg.market_id, leg.side, OrderType.TAKER, remainder, price_limit
                )
                orders.append(replacement)
                fills.extend(replacement_fills)

        fill_edges: dict[str, float] = {}
        if leg.win_probability is not None:
            for fill in fills:
                fill_edges[fill.fill_id] = (
                    leg.win_probability - fill.price if fill.side == OrderSide.BUY else fill.price - leg.win_probability
                )
        return orders, fills, fill_edges

    def _recover_second_leg(self, state: StateEngine, all_orders: list[Order], all_fills: list[Fill], leg_fill_ratio: dict[str, float]) -> tuple[bool, str]:
        """If one leg of a multi-leg decision filled far more than the
        other, the position is no longer hedged as intended. Flatten the
        over-filled leg back down to the under-filled leg's ratio."""
        ratios = list(leg_fill_ratio.values())
        if not ratios or max(ratios) - min(ratios) <= 0.5:
            return False, "ok"

        over_leg_id = max(leg_fill_ratio, key=leg_fill_ratio.get)
        under_ratio = min(ratios)
        over_fills = [f for f in all_fills if f.market_id == over_leg_id]
        if not over_fills:
            return False, "ok"
        over_filled_size = sum(f.size for f in over_fills)
        target_size = over_filled_size * (under_ratio / max(leg_fill_ratio[over_leg_id], 1e-9))
        unwind_size = over_filled_size - target_size
        if unwind_size <= 1e-6:
            return False, "ok"

        unwind_side = OrderSide.SELL if over_fills[0].side == OrderSide.BUY else OrderSide.BUY
        for chunk in self._slice(unwind_size):
            order, fills = self._fill_child(state, over_leg_id, unwind_side, OrderType.TAKER, chunk)
            all_orders.append(order)
            all_fills.extend(fills)
        return True, f"second-leg imbalance on {over_leg_id}, unwound {unwind_size:.2f} shares"

    def execute(self, decision: PositionDecision, risk_decision: RiskDecision, state: StateEngine) -> ExecutionResult:
        if not risk_decision.approved or decision.kind == PositionDecisionKind.NO_TRADE:
            return ExecutionResult(orders=[], fills=[], recovered=False, notes="not executed")

        all_orders: list[Order] = []
        all_fills: list[Fill] = []
        all_fill_edges: dict[str, float] = {}
        leg_fill_ratio: dict[str, float] = {}

        for leg in decision.legs:
            scale = risk_decision.size_scale if leg.side == OrderSide.BUY else 1.0
            requested = leg.size * scale
            orders, fills, fill_edges = self._execute_leg(state, decision.kind, leg, scale)
            all_orders.extend(orders)
            all_fills.extend(fills)
            all_fill_edges.update(fill_edges)
            filled = sum(f.size for f in fills)
            leg_fill_ratio[leg.market_id] = filled / requested if requested > 0 else 0.0

        recovered, notes = (False, "ok")
        if len(decision.legs) > 1:
            recovered, notes = self._recover_second_leg(state, all_orders, all_fills, leg_fill_ratio)

        if not self._reconcile(state, all_fills):
            notes += "; reconciliation mismatch between local position and fill ledger"

        return ExecutionResult(orders=all_orders, fills=all_fills, recovered=recovered, notes=notes, fill_edges=all_fill_edges)

    def _reconcile(self, state: StateEngine, fills: list[Fill]) -> bool:
        """Verify each order's recorded filled_size agrees with the sum of
        its fills. Against a real exchange this is where local state gets
        diffed against exchange-reported balances/open orders; against the
        mock exchange it's a self-consistency check on our own ledger, but
        the seam -- and the failure mode it guards against -- is real."""
        filled_by_order: dict[str, float] = {}
        for fill in fills:
            filled_by_order[fill.order_id] = filled_by_order.get(fill.order_id, 0.0) + fill.size
        for order_id, total_filled in filled_by_order.items():
            order = state.orders.get(order_id)
            if order is None or abs(order.filled_size - total_filled) > 1e-6:
                return False
        return True
