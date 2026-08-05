"""Execution Engine.

Turns a selected EVOpportunity into a sized order and routes it to the right
venue connector. Defaults to paper trading: every fill is recorded to an
in-memory (and optionally file-backed) ledger instead of touching a real
order book.

Live trading is a hard-to-reverse action -- it moves real money -- so it is
gated by two independent switches that must both be explicit:
  1. `Settings.dry_run` must be False (env var PROB_ENGINE_DRY_RUN=false)
  2. the caller must pass `confirm_live=True` to `execute()`
Neither switch alone is enough; this is intentional.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from prob_engine.config import Settings
from prob_engine.connectors.base import ConnectorError, MarketConnector
from prob_engine.models import EVOpportunity, OrderRequest, OrderResult, Venue


class ExecutionError(RuntimeError):
    pass


@dataclass
class ExecutionEngine:
    settings: Settings
    connectors: dict[Venue, MarketConnector]
    bankroll_usd: float
    ledger_path: Path | None = None
    ledger: list[OrderResult] = field(default_factory=list)

    def size_position(self, opportunity: EVOpportunity) -> float:
        """Fractional-Kelly position size in USD, capped by the configured hard limit."""
        sized = opportunity.kelly_fraction * self.bankroll_usd
        return max(0.0, min(sized, self.settings.max_position_usd))

    def execute(
        self, opportunity: EVOpportunity, confirm_live: bool = False
    ) -> OrderResult:
        size_usd = self.size_position(opportunity)
        if size_usd <= 0:
            raise ExecutionError(
                f"sized position for {opportunity.market_id} is $0; not trading"
            )

        connector = self.connectors.get(opportunity.venue)
        if connector is None:
            raise ExecutionError(f"no connector configured for venue {opportunity.venue}")

        dry_run = True
        if not self.settings.dry_run:
            if not confirm_live:
                raise ExecutionError(
                    "settings.dry_run is False but confirm_live was not passed to "
                    "execute(); refusing to place a live order. This double check "
                    "exists so live trading never happens by accident."
                )
            dry_run = False

        order = OrderRequest(
            venue=opportunity.venue,
            market_id=opportunity.market_id,
            outcome_id=opportunity.outcome.outcome_id,
            side=opportunity.outcome.side,
            limit_price=opportunity.entry_price,
            size_usd=size_usd,
        )

        try:
            result = connector.place_order(order, dry_run=dry_run)
        except ConnectorError as exc:
            raise ExecutionError(f"order placement failed: {exc}") from exc

        self._record(result)
        return result

    def _record(self, result: OrderResult) -> None:
        self.ledger.append(result)
        if self.ledger_path is None:
            return
        entry = {
            "submitted_at": result.submitted_at,
            "venue": result.request.venue.value,
            "market_id": result.request.market_id,
            "side": result.request.side.value,
            "size_usd": result.request.size_usd,
            "limit_price": result.request.limit_price,
            "dry_run": result.dry_run,
            "accepted": result.accepted,
            "venue_order_id": result.venue_order_id,
            "message": result.message,
        }
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
