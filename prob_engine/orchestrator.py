"""Wires the three venue connectors -> Best EV Selector -> Execution Engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from prob_engine.config import Settings
from prob_engine.connectors.base import ConnectorError, MarketConnector
from prob_engine.connectors.kalshi import KalshiConnector
from prob_engine.connectors.polymarket import PolymarketConnector
from prob_engine.connectors.worldxyz import WorldXyzConnector
from prob_engine.execution.engine import ExecutionEngine
from prob_engine.models import EVOpportunity, Market, OrderResult, Venue
from prob_engine.selector.ev_selector import EVSelector

logger = logging.getLogger(__name__)


@dataclass
class ProbabilityEngine:
    settings: Settings
    connectors: dict[Venue, MarketConnector]
    selector: EVSelector
    execution: ExecutionEngine

    @classmethod
    def build(cls, settings: Settings | None = None, bankroll_usd: float = 100.0) -> "ProbabilityEngine":
        settings = settings or Settings.from_env()
        connectors: dict[Venue, MarketConnector] = {
            Venue.WORLDXYZ: WorldXyzConnector(settings),
            Venue.POLYMARKET: PolymarketConnector(settings),
            Venue.KALSHI: KalshiConnector(settings),
        }
        return cls(
            settings=settings,
            connectors=connectors,
            selector=EVSelector(settings),
            execution=ExecutionEngine(
                settings=settings, connectors=connectors, bankroll_usd=bankroll_usd
            ),
        )

    def fetch_markets(self, query: str, limit_per_venue: int = 10) -> list[Market]:
        """Pull candidate markets for `query` from every venue. A single venue
        being down (rate-limited, auth misconfigured, network blip) does not
        abort the whole scan -- it's just logged and skipped.
        """
        markets: list[Market] = []
        for venue, connector in self.connectors.items():
            try:
                markets.extend(connector.list_markets(query=query, limit=limit_per_venue))
            except ConnectorError as exc:
                logger.warning("skipping %s: %s", venue.value, exc)
        return markets

    def find_best_opportunity(
        self, query: str, fair_probability_yes: float, limit_per_venue: int = 10
    ) -> EVOpportunity | None:
        markets = self.fetch_markets(query, limit_per_venue=limit_per_venue)
        return self.selector.select_best(markets, fair_probability_yes)

    def run_once(
        self,
        query: str,
        fair_probability_yes: float,
        confirm_live: bool = False,
        limit_per_venue: int = 10,
    ) -> OrderResult | None:
        opportunity = self.find_best_opportunity(query, fair_probability_yes, limit_per_venue)
        if opportunity is None:
            logger.info("no opportunity for %r cleared min_edge=%s", query, self.settings.min_edge)
            return None
        logger.info(
            "best EV: %s %s %s @ %.3f edge=%.3f ev=%.3f",
            opportunity.venue.value,
            opportunity.market_id,
            opportunity.outcome.side.value,
            opportunity.entry_price,
            opportunity.edge,
            opportunity.expected_value,
        )
        return self.execution.execute(opportunity, confirm_live=confirm_live)
