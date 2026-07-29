"""Small builders for constructing state-engine objects directly in tests,
without going through the mock data source (which is exercised by its own
end-to-end test)."""
from __future__ import annotations

from datetime import datetime, timedelta

from trading_system.models import (
    Asset,
    Market,
    MarketSide,
    MarketStatus,
    OrderBookLevel,
    OrderBookSnapshot,
)

NOW = datetime(2026, 1, 1, 12, 0, 0)


def make_market(
    asset: Asset = Asset.BTC,
    side: MarketSide = MarketSide.UP,
    opening_price: float = 65_000.0,
    resolution_in: timedelta = timedelta(minutes=15),
    paired_market_id: str | None = "paired",
    market_id: str | None = None,
) -> Market:
    return Market(
        market_id=market_id or f"{asset.value}-{side.value}-test",
        asset=asset,
        side=side,
        opening_price=opening_price,
        open_time=NOW,
        resolution_time=NOW + resolution_in,
        status=MarketStatus.OPEN,
        paired_market_id=paired_market_id,
    )


def make_book(market_id: str, bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        market_id=market_id,
        timestamp=NOW,
        bids=tuple(OrderBookLevel(p, s) for p, s in bids),
        asks=tuple(OrderBookLevel(p, s) for p, s in asks),
    )
