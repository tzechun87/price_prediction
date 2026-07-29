"""Feature Engine: turns raw state (price history, order books, trades)
into the signals the Pricing Engine consumes -- momentum, volatility,
distance from open, book imbalance, trade flow, cross-market spread, and
time remaining.
"""
from __future__ import annotations

import statistics
from typing import Iterable, Sequence

from trading_system.config import FeatureConfig
from trading_system.models import Asset, FeatureVector, OrderBookLevel, OrderSide, PriceTick, Trade
from trading_system.state_engine.state import MarketView


def _returns(ticks: Sequence[PriceTick], window: int) -> list[float]:
    prices = [t.price for t in ticks[-(window + 1):]]
    return [(b - a) / a for a, b in zip(prices, prices[1:]) if a]


def _momentum(ticks: Sequence[PriceTick], window: int) -> float:
    if len(ticks) < 2:
        return 0.0
    recent = ticks[-(window + 1):]
    start, end = recent[0].price, recent[-1].price
    return (end - start) / start if start else 0.0


def _volatility(ticks: Sequence[PriceTick], window: int) -> float:
    rets = _returns(ticks, window)
    if len(rets) < 2:
        return 0.0
    return statistics.pstdev(rets)


def _book_volume(levels: Iterable[OrderBookLevel]) -> float:
    return sum(level.size for level in levels)


def _book_imbalance(view: MarketView) -> float:
    book = view.order_book
    if book is None or (not book.bids and not book.asks):
        return 0.0
    bid_vol = _book_volume(book.bids)
    ask_vol = _book_volume(book.asks)
    total = bid_vol + ask_vol
    return (bid_vol - ask_vol) / total if total else 0.0


def _trade_flow(trades: Sequence[Trade]) -> float:
    if not trades:
        return 0.0
    signed = sum(t.size if t.side == OrderSide.BUY else -t.size for t in trades)
    total = sum(t.size for t in trades)
    return signed / total if total else 0.0


class FeatureEngine:
    def __init__(self, config: FeatureConfig):
        self._config = config

    def _asset_momentum(self, view: MarketView) -> float:
        return _momentum(view.price_history, self._config.momentum_window)

    def compute_all(self, views: Sequence[MarketView]) -> dict[str, FeatureVector]:
        """Compute features for every active market. Cross-market spread for
        a given market compares its asset's momentum against the mean
        momentum of the other tracked assets -- a simple divergence signal,
        distinct from the pair-level UP/DOWN mispricing the Opportunity
        Engine checks separately.
        """
        momentum_by_asset: dict[Asset, float] = {}
        for view in views:
            momentum_by_asset.setdefault(view.market.asset, self._asset_momentum(view))

        out: dict[str, FeatureVector] = {}
        for view in views:
            asset = view.market.asset
            others = [m for a, m in momentum_by_asset.items() if a != asset]
            cross_spread = momentum_by_asset[asset] - (statistics.fmean(others) if others else 0.0)

            out[view.market.market_id] = FeatureVector(
                market_id=view.market.market_id,
                timestamp=view.market.open_time if not view.price_history else view.price_history[-1].timestamp,
                momentum=momentum_by_asset[asset],
                volatility=_volatility(view.price_history, self._config.volatility_window),
                distance_from_open=(
                    (view.price_history[-1].price - view.market.opening_price) / view.market.opening_price
                    if view.price_history and view.market.opening_price
                    else 0.0
                ),
                book_imbalance=_book_imbalance(view),
                trade_flow=_trade_flow(view.trade_history),
                cross_market_spread=cross_spread,
                time_remaining_s=view.time_remaining_s,
            )
        return out
