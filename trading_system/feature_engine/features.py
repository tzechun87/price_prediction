"""Feature Engine: turns raw state (price history, order books, trades)
into the signals the Pricing Engine consumes -- realized volatility (the
input the option-pricing fair value actually needs), spot/strike, momentum,
distance from open, book imbalance, trade flow, cross-market spread (+ its
z-score), and time remaining.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Deque, Iterable, Sequence

from trading_system.config import FeatureConfig
from trading_system.models import Asset, FeatureVector, OrderBookLevel, OrderSide, PriceTick, Trade
from trading_system.state_engine.state import MarketView


def _log_returns(ticks: Sequence[PriceTick], window: int) -> list[float]:
    prices = [t.price for t in ticks[-(window + 1):]]
    return [math.log(b / a) for a, b in zip(prices, prices[1:]) if a > 0 and b > 0]


def _momentum(ticks: Sequence[PriceTick], window: int) -> float:
    if len(ticks) < 2:
        return 0.0
    recent = ticks[-(window + 1):]
    start, end = recent[0].price, recent[-1].price
    return (end - start) / start if start else 0.0


def price_volatility(ticks: Sequence[PriceTick], window: int) -> float:
    """Realized per-tick volatility: stdev of trailing log returns. With a
    1-tick-per-second feed this is directly the sigma the option-pricing
    formula needs, scaled by sqrt(tau) at the point of use."""
    rets = _log_returns(ticks, window)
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


def cross_market_zscore(current_spread: float, average_spread: float, spread_standard_deviation: float) -> float:
    if spread_standard_deviation <= 0:
        raise ValueError("Standard deviation must be positive")
    return (current_spread - average_spread) / spread_standard_deviation


class FeatureEngine:
    def __init__(self, config: FeatureConfig):
        self._config = config
        self._spread_history: dict[Asset, Deque[float]] = {}

    def _asset_momentum(self, view: MarketView) -> float:
        return _momentum(view.price_history, self._config.momentum_window)

    def _spread_zscore(self, asset: Asset, current_spread: float) -> float:
        history = self._spread_history.setdefault(asset, deque(maxlen=self._config.cross_market_window))
        zscore = 0.0
        if len(history) >= 5:
            mean = statistics.fmean(history)
            std = statistics.pstdev(history)
            if std > 0:
                zscore = cross_market_zscore(current_spread, mean, std)
        history.append(current_spread)
        return zscore

    def compute_all(self, views: Sequence[MarketView]) -> dict[str, FeatureVector]:
        """Compute features for every active market. Cross-market spread for
        a given market compares its asset's momentum against the mean
        momentum of the other tracked assets; the z-score normalizes that
        spread against its own rolling mean/stdev so "unusual" is judged
        relative to how noisy the spread normally is, not a fixed cutoff.
        This is distinct from the pair-level UP/DOWN mispricing the
        Opportunity Engine checks separately.
        """
        momentum_by_asset: dict[Asset, float] = {}
        for view in views:
            momentum_by_asset.setdefault(view.market.asset, self._asset_momentum(view))

        spread_by_asset: dict[Asset, float] = {}
        for asset, momentum in momentum_by_asset.items():
            others = [m for a, m in momentum_by_asset.items() if a != asset]
            spread_by_asset[asset] = momentum - (statistics.fmean(others) if others else 0.0)

        zscore_by_asset = {asset: self._spread_zscore(asset, spread) for asset, spread in spread_by_asset.items()}

        out: dict[str, FeatureVector] = {}
        for view in views:
            asset = view.market.asset
            spot = view.price_history[-1].price if view.price_history else view.market.opening_price
            out[view.market.market_id] = FeatureVector(
                market_id=view.market.market_id,
                timestamp=view.market.open_time if not view.price_history else view.price_history[-1].timestamp,
                momentum=momentum_by_asset[asset],
                volatility=price_volatility(view.price_history, self._config.volatility_window),
                distance_from_open=(
                    (spot - view.market.opening_price) / view.market.opening_price if view.market.opening_price else 0.0
                ),
                book_imbalance=_book_imbalance(view),
                trade_flow=_trade_flow(view.trade_history),
                cross_market_spread=spread_by_asset[asset],
                cross_market_zscore=zscore_by_asset[asset],
                time_remaining_s=view.time_remaining_s,
                spot_price=spot,
                strike_price=view.market.opening_price,
            )
        return out
