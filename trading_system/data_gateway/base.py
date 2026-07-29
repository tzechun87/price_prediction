"""Data source interface. Real implementations (WebSocket/REST clients for
BTC/ETH/SOL prices, the resolution feed, and the Polymarket CLOB) implement
this against `MockDataSource` here to swap in live connectivity later.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Union

from trading_system.models import Market, OrderBookSnapshot, PriceTick, Trade

GatewayEvent = Union[PriceTick, OrderBookSnapshot, Trade, Market]


class DataSource(ABC):
    """A connectable, streamable source of market data.

    Implementations are expected to handle their own reconnection at the
    transport level; the `DataGateway` adds a protocol-level safety net
    (timestamp validation, dedup, staleness detection) on top.
    """

    @abstractmethod
    def connect(self) -> None:
        """Establish the underlying connection (WebSocket handshake, etc.)."""

    @abstractmethod
    def stream(self) -> Iterator[GatewayEvent]:
        """Yield events as they arrive. May raise on transport failure;
        callers are responsible for reconnect/retry."""

    @abstractmethod
    def close(self) -> None:
        """Release any underlying connection/resources."""
