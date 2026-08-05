"""Best EV Selector.

Takes a "fair" probability estimate for a binary event (from wherever you get
that -- a model, a consensus of the venues themselves, an analyst) plus the
same event's quotes from one or more venues, and picks whichever tradeable
outcome across those venues has the highest positive expected value after
fees, subject to a minimum-edge cutoff so noise doesn't trigger trades.
"""

from __future__ import annotations

from dataclasses import dataclass

from prob_engine.config import Settings
from prob_engine.models import EVOpportunity, Market, Side


@dataclass
class EVSelector:
    settings: Settings

    def score_market(self, market: Market, fair_probability_yes: float) -> list[EVOpportunity]:
        """Score every outcome of a single market against the fair-probability estimate."""
        opportunities = []
        for outcome in market.outcomes:
            fair_p = (
                fair_probability_yes
                if outcome.side == Side.YES
                else 1 - fair_probability_yes
            )
            price = outcome.ask_price
            if price <= 0 or price >= 1:
                continue  # no meaningful quote to trade against

            effective_cost = price * (1 + market.taker_fee_bps)
            edge = fair_p - price
            expected_value = (fair_p / effective_cost) - 1 if effective_cost > 0 else 0.0
            kelly = self._kelly_fraction(fair_p, price)

            opportunities.append(
                EVOpportunity(
                    venue=market.venue,
                    market_id=market.market_id,
                    market_title=market.title,
                    outcome=outcome,
                    fair_probability=fair_p,
                    entry_price=price,
                    edge=edge,
                    expected_value=expected_value,
                    kelly_fraction=kelly,
                )
            )
        return opportunities

    def select_best(
        self, markets: list[Market], fair_probability_yes: float
    ) -> EVOpportunity | None:
        """Score `markets` (assumed to describe the same real-world event across
        venues) and return the single best opportunity, or None if nothing clears
        `settings.min_edge`.
        """
        candidates = [
            opp
            for market in markets
            for opp in self.score_market(market, fair_probability_yes)
            if opp.edge >= self.settings.min_edge and opp.expected_value > 0
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda opp: opp.expected_value)

    def _kelly_fraction(self, fair_p: float, price: float) -> float:
        if price <= 0 or price >= 1:
            return 0.0
        b = (1 - price) / price  # net odds: win b per $1 staked, lose $1 on a miss
        f = fair_p - (1 - fair_p) / b
        return max(0.0, min(f, self.settings.max_kelly_fraction))
