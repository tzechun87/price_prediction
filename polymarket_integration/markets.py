"""
ETH market discovery on Polymarket.

Searches the Gamma API for active markets related to the ETH price and
returns structured Market objects that the Trader can act on.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Keywords used to identify ETH price markets
_ETH_KEYWORDS = ["ethereum", "eth"]
_PRICE_KEYWORDS = ["price", "above", "below", "higher", "lower", "reach", "exceed"]


@dataclass
class Market:
    """A simplified view of a single Polymarket prediction market."""

    condition_id: str
    question: str
    # YES token ID (used to buy the "price will be above X" outcome)
    yes_token_id: str
    # NO token ID (used to buy the "price will be below X" outcome)
    no_token_id: str
    # Current mid-market price for YES token (0-1), if available
    yes_price: Optional[float] = None
    # Strike price extracted from the question (e.g. 2000 for "ETH above $2000")
    strike_price: Optional[float] = None
    # Raw market payload from the Gamma API
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def is_above_market(self) -> bool:
        """True if the YES outcome corresponds to ETH price being ABOVE the strike."""
        q = self.question.lower()
        return any(w in q for w in ("above", "higher", "exceed", "over", "reach"))

    @property
    def is_below_market(self) -> bool:
        """True if the YES outcome corresponds to ETH price being BELOW the strike."""
        q = self.question.lower()
        return any(w in q for w in ("below", "under", "lower"))


class MarketFinder:
    """Discovers and filters relevant ETH price markets from Polymarket."""

    def __init__(self, client) -> None:
        self._client = client

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def find_eth_price_markets(
        self, current_eth_price: float, max_results: int = 20
    ) -> list[Market]:
        """Return active ETH price markets relevant to ``current_eth_price``.

        Markets are filtered to those whose strike price is within +-30% of
        the current price, and whose mid-market YES price is between 0.10
        and 0.90 (i.e. there is genuine uncertainty).
        """
        raw_markets = self._fetch_candidates()
        markets = []
        for raw in raw_markets:
            market = self._parse_market(raw)
            if market is None:
                continue
            markets.append(market)

        # Filter to markets with a sensible strike price
        lower_bound = current_eth_price * 0.70
        upper_bound = current_eth_price * 1.30
        filtered = [
            m
            for m in markets
            if m.strike_price is None
            or (lower_bound <= m.strike_price <= upper_bound)
        ]

        # Fetch live mid-market prices and filter out near-certain outcomes
        result = []
        for m in filtered[:max_results]:
            price = self._client.get_midpoint(m.yes_token_id)
            m.yes_price = price
            if price is not None and not (0.05 < price < 0.95):
                logger.debug(
                    "Skipping market '%s': YES price %.3f is near-certain.",
                    m.question,
                    price,
                )
                continue
            result.append(m)

        logger.info("Found %d relevant ETH price markets.", len(result))
        return result

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _fetch_candidates(self) -> list[dict]:
        """Pull candidate markets from the Gamma API."""
        candidates: list[dict] = []
        for keyword in ("ETH price", "Ethereum price", "ETH above", "ETH below"):
            try:
                batch = self._client.get_markets(query_string=keyword, limit=50)
                candidates.extend(batch)
            except Exception as exc:
                logger.warning("Market search for '%s' failed: %s", keyword, exc)

        # De-duplicate by condition_id
        seen: set[str] = set()
        unique = []
        for m in candidates:
            cid = m.get("conditionId") or m.get("condition_id") or m.get("id", "")
            if cid and cid not in seen:
                seen.add(cid)
                unique.append(m)
        return unique

    def _parse_market(self, raw: dict) -> Optional[Market]:
        """Convert a raw Gamma API market dict into a ``Market`` object."""
        question = raw.get("question", "")
        if not question:
            return None

        q_lower = question.lower()
        is_eth = any(kw in q_lower for kw in _ETH_KEYWORDS)
        is_price = any(kw in q_lower for kw in _PRICE_KEYWORDS)
        if not (is_eth and is_price):
            return None

        # Extract token IDs from the "tokens" array
        tokens: list[dict] = raw.get("tokens", [])
        yes_token_id = None
        no_token_id = None
        for tok in tokens:
            outcome = tok.get("outcome", "").upper()
            if outcome == "YES":
                yes_token_id = tok.get("token_id") or tok.get("tokenId")
            elif outcome == "NO":
                no_token_id = tok.get("token_id") or tok.get("tokenId")

        if not yes_token_id or not no_token_id:
            return None

        condition_id = (
            raw.get("conditionId")
            or raw.get("condition_id")
            or raw.get("id", "")
        )

        return Market(
            condition_id=condition_id,
            question=question,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
            strike_price=_extract_strike_price(question),
            raw=raw,
        )


# ------------------------------------------------------------------ #
# Utility
# ------------------------------------------------------------------ #

def _extract_strike_price(question: str) -> Optional[float]:
    """Parse a dollar amount from a market question string.

    Examples handled:
    - "Will ETH be above $2,500 on May 1?"  -> 2500.0
    - "ETH price above 3000 USDC by end of month" -> 3000.0
    """
    # Match patterns like $2,500 or $2500 or 3000 USDC
    patterns = [
        r"\$\s?([\d,]+(?:\.\d+)?)",      # $2,500 or $2500.00
        r"([\d,]+(?:\.\d+)?)\s?(?:usdc|usd|dollars?)",  # 3000 USDC
        r"(?:above|below|over|under|reach|exceed)\s+\$?\s?([\d,]+(?:\.\d+)?)",
    ]
    for pat in patterns:
        match = re.search(pat, question, re.IGNORECASE)
        if match:
            raw_num = match.group(1).replace(",", "")
            try:
                return float(raw_num)
            except ValueError:
                continue
    return None
