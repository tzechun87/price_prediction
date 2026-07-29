"""Simulated data source standing in for the real external feeds:
BTC/ETH/SOL price streams, the market resolution feed, and the Polymarket
CLOB order book. Produces a plausible, internally-consistent stream of
PriceTick / OrderBookSnapshot / Trade / Market events so the rest of the
pipeline can be developed and tested without live credentials.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta
from typing import Iterator

from trading_system.data_gateway.base import DataSource, GatewayEvent
from trading_system.models import (
    Asset,
    Market,
    MarketSide,
    MarketStatus,
    OrderBookLevel,
    OrderBookSnapshot,
    OrderSide,
    PriceTick,
    Trade,
)

_STARTING_PRICES = {Asset.BTC: 65_000.0, Asset.ETH: 3_400.0, Asset.SOL: 165.0}
_VOL_BPS = {Asset.BTC: 8.0, Asset.ETH: 12.0, Asset.SOL: 20.0}  # per-tick vol, bps


class MockDataSource(DataSource):
    def __init__(self, *, seed: int | None = None, market_duration: timedelta = timedelta(minutes=15)):
        self._rng = random.Random(seed)
        self._connected = False
        self._prices = dict(_STARTING_PRICES)
        self._now = datetime.utcnow()
        self._market_duration = market_duration
        self._markets: dict[Asset, Market] = {}
        self._down_markets: dict[Asset, Market] = {}
        self._opening_prices: dict[Asset, float] = {}
        self._tick_count = 0
        self._initial_events: list[Market] = []
        for asset in Asset:
            up, down = self._spawn_pair(asset)
            self._initial_events += [up, down]

    def connect(self) -> None:
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def _spawn_pair(self, asset: Asset) -> tuple[Market, Market]:
        price = self._prices[asset]
        self._opening_prices[asset] = price
        up_id = f"{asset.value}-UP-{int(self._now.timestamp())}"
        down_id = f"{asset.value}-DOWN-{int(self._now.timestamp())}"
        resolution = self._now + self._market_duration
        up = Market(up_id, asset, MarketSide.UP, price, self._now, resolution, paired_market_id=down_id)
        down = Market(down_id, asset, MarketSide.DOWN, price, self._now, resolution, paired_market_id=up_id)
        self._markets[asset] = up
        self._down_markets[asset] = down
        return up, down

    def _roll_markets_if_needed(self) -> Iterator[Market]:
        for asset in Asset:
            market = self._markets[asset]
            if self._now >= market.resolution_time and market.status != MarketStatus.RESOLVED:
                market.status = MarketStatus.RESOLVED
                self._down_markets[asset].status = MarketStatus.RESOLVED
                yield market
                yield self._down_markets[asset]
                new_up, new_down = self._spawn_pair(asset)
                yield new_up
                yield new_down

    def _next_price(self, asset: Asset) -> float:
        vol = _VOL_BPS[asset] / 10_000.0
        shock = self._rng.gauss(0, vol)
        self._prices[asset] *= 1 + shock
        return self._prices[asset]

    def _order_book_for(self, market: Market, implied_prob: float) -> OrderBookSnapshot:
        mid = min(max(implied_prob, 0.01), 0.99)
        spread = 0.01 + self._rng.random() * 0.01
        bids, asks = [], []
        bid_px, ask_px = mid - spread / 2, mid + spread / 2
        for i in range(5):
            size = round(10 + self._rng.random() * 40, 2)
            bids.append(OrderBookLevel(round(max(bid_px - i * 0.005, 0.001), 4), size))
            asks.append(OrderBookLevel(round(min(ask_px + i * 0.005, 0.999), 4), size))
        return OrderBookSnapshot(market.market_id, self._now, tuple(bids), tuple(asks))

    def stream(self) -> Iterator[GatewayEvent]:
        if not self._connected:
            raise RuntimeError("call connect() before stream()")
        yield from self._initial_events
        while True:
            self._tick_count += 1
            self._now += timedelta(seconds=1)

            for market in self._roll_markets_if_needed():
                yield market  # resolved market event

            for asset in Asset:
                price = self._next_price(asset)
                yield PriceTick(asset, price, self._now)

                market = self._markets[asset]
                open_price = self._opening_prices[asset]
                # crude probability model driving the *simulated* market, not
                # the real pricing engine's estimate
                drift = (price - open_price) / open_price
                implied_up = 0.5 + max(min(drift * 8, 0.45), -0.45)
                up_book = self._order_book_for(market, implied_up)
                down_market = self._down_markets[asset]
                down_book = self._order_book_for(down_market, 1 - implied_up)
                yield up_book
                yield down_book

                if self._rng.random() < 0.3:
                    side = OrderSide.BUY if self._rng.random() < 0.5 else OrderSide.SELL
                    trade_price = up_book.best_ask.price if side == OrderSide.BUY else up_book.best_bid.price
                    yield Trade(market.market_id, trade_price, round(self._rng.random() * 10, 2), side, self._now)
