"""State Engine: the single source of truth for market state, order books,
positions, orders, fills, opening prices, resolution times, and available
collateral. Every other engine reads from here rather than holding its own
copy of the world.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Deque, Optional

from trading_system.config import SystemConfig
from trading_system.models import (
    Asset,
    Fill,
    Market,
    MarketSide,
    MarketStatus,
    Order,
    OrderBookSnapshot,
    OrderSide,
    OrderStatus,
    Position,
    PriceTick,
    Trade,
)

_HISTORY_LEN = 1000  # >= 15 minutes of 1-second ticks, so the option-pricing realized-vol window never gets truncated


@dataclass
class MarketView:
    """A read-only bundle of everything the downstream engines need about
    one market plus its complementary pair, assembled on demand."""

    market: Market
    paired_market: Optional[Market]
    order_book: Optional[OrderBookSnapshot]
    paired_order_book: Optional[OrderBookSnapshot]
    price_history: tuple[PriceTick, ...]
    trade_history: tuple[Trade, ...]
    position: Position
    time_remaining_s: float


class StateEngine:
    def __init__(self, config: SystemConfig, *, now: Optional[datetime] = None):
        self._config = config
        self.markets: dict[str, Market] = {}
        self.active_market_by_asset: dict[Asset, str] = {}
        self.order_books: dict[str, OrderBookSnapshot] = {}
        self.positions: dict[str, Position] = {}
        self.orders: dict[str, Order] = {}
        self.fills: list[Fill] = []
        self.price_history: dict[Asset, Deque[PriceTick]] = {a: deque(maxlen=_HISTORY_LEN) for a in Asset}
        self.trade_history: dict[str, Deque[Trade]] = {}
        self.available_collateral: float = config.starting_collateral
        self.realized_pnl: float = 0.0
        self._now: datetime = now or datetime.utcnow()

    # -- ingestion -----------------------------------------------------
    def on_price_tick(self, tick: PriceTick) -> None:
        self._now = max(self._now, tick.timestamp)
        self.price_history[tick.asset].append(tick)

    def on_order_book(self, snapshot: OrderBookSnapshot) -> None:
        self._now = max(self._now, snapshot.timestamp)
        self.order_books[snapshot.market_id] = snapshot

    def on_trade(self, trade: Trade) -> None:
        self._now = max(self._now, trade.timestamp)
        self.trade_history.setdefault(trade.market_id, deque(maxlen=_HISTORY_LEN)).append(trade)

    def on_market_event(self, market: Market) -> None:
        self.markets[market.market_id] = market
        if market.status == MarketStatus.RESOLVED:
            self._settle_market(market)
        elif market.paired_market_id is not None:
            # a fresh UP/DOWN pair spawned; only the UP leg becomes "active"
            # for asset-level lookups, the DOWN leg is reached via pairing
            if market.side == MarketSide.UP:
                self.active_market_by_asset[market.asset] = market.market_id

    def _settle_market(self, market: Market) -> None:
        ticks = self.price_history.get(market.asset)
        final_price = ticks[-1].price if ticks else market.opening_price
        went_up = final_price >= market.opening_price
        pays_out = (went_up and market.side == MarketSide.UP) or (not went_up and market.side == MarketSide.DOWN)
        position = self.positions.get(market.market_id)
        if position and position.size:
            payout = position.size * (1.0 if pays_out else 0.0)
            cost_basis = position.size * position.avg_price
            self.realized_pnl += payout - cost_basis
            self.available_collateral += payout
            position.size = 0.0
            position.avg_price = 0.0
        self.order_books.pop(market.market_id, None)

    # -- order/fill bookkeeping -----------------------------------------
    def record_order(self, order: Order) -> None:
        self.orders[order.order_id] = order

    def update_order_status(self, order_id: str, status: OrderStatus, filled_size: Optional[float] = None) -> None:
        order = self.orders[order_id]
        order.status = status
        if filled_size is not None:
            order.filled_size = filled_size

    def record_fill(self, fill: Fill) -> None:
        self.fills.append(fill)
        position = self.positions.setdefault(fill.market_id, Position(fill.market_id))
        position.apply_fill(fill)
        cash_flow = fill.price * fill.size
        if fill.side == OrderSide.BUY:
            self.available_collateral -= cash_flow + fill.fee
        else:
            self.available_collateral += cash_flow - fill.fee

    # -- reads -----------------------------------------------------------
    def get_market_view(self, market_id: str) -> Optional[MarketView]:
        market = self.markets.get(market_id)
        if market is None:
            return None
        paired = self.markets.get(market.paired_market_id) if market.paired_market_id else None
        position = self.positions.get(market_id, Position(market_id))
        remaining = (market.resolution_time - self._now).total_seconds()
        return MarketView(
            market=market,
            paired_market=paired,
            order_book=self.order_books.get(market_id),
            paired_order_book=self.order_books.get(paired.market_id) if paired else None,
            price_history=tuple(self.price_history.get(market.asset, ())),
            trade_history=tuple(self.trade_history.get(market_id, ())),
            position=position,
            time_remaining_s=max(remaining, 0.0),
        )

    def active_market_views(self) -> list[MarketView]:
        """Views for every non-resolved market (both the UP and DOWN leg of
        each pair) -- pricing and opportunity detection need both legs."""
        views = []
        for market_id, market in self.markets.items():
            if market.status == MarketStatus.RESOLVED:
                continue
            view = self.get_market_view(market_id)
            if view is not None:
                views.append(view)
        return views

    def total_exposure_by_asset(self, asset: Asset) -> float:
        total = 0.0
        for market_id, position in self.positions.items():
            market = self.markets.get(market_id)
            if market and market.asset == asset:
                total += abs(position.size) * max(position.avg_price, 0.0)
        return total

    @property
    def now(self) -> datetime:
        return self._now
