"""Common interface every venue connector implements.

Keeping this thin means the selector and execution engine never need to know
which venue a `Market`/`OrderRequest` came from beyond the `Venue` tag already
carried on the model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from prob_engine.models import Market, OrderRequest, OrderResult


class MarketConnector(ABC):
    """Read/write access to one prediction-market venue."""

    venue_name: str

    @abstractmethod
    def list_markets(self, query: str | None = None, limit: int = 50) -> list[Market]:
        """Return currently open binary markets, optionally filtered by a text query."""

    @abstractmethod
    def get_market(self, market_id: str) -> Market:
        """Return the latest quote snapshot for a single market."""

    @abstractmethod
    def place_order(self, order: OrderRequest, dry_run: bool = True) -> OrderResult:
        """Submit an order. When dry_run=True, no network call that could move funds
        is made — the connector must return a synthetic OrderResult describing what
        *would* happen instead.
        """


class ConnectorError(RuntimeError):
    """Raised for venue API failures (HTTP errors, malformed responses, auth issues)."""
