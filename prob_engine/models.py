"""Shared data types passed between connectors, the selector, and the execution engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum


class Venue(str, Enum):
    WORLDXYZ = "worldxyz"
    POLYMARKET = "polymarket"
    KALSHI = "kalshi"


class Side(str, Enum):
    YES = "yes"
    NO = "no"


@dataclass(frozen=True)
class Outcome:
    """A single tradeable outcome (e.g. the YES side of a binary market)."""

    outcome_id: str
    label: str
    side: Side
    # Best available price to BUY this outcome, in [0, 1] (dollars per $1 payout).
    ask_price: float
    # Best available price to SELL this outcome, in [0, 1].
    bid_price: float | None = None
    # Depth available at ask_price, in shares/contracts.
    ask_size: float | None = None


@dataclass(frozen=True)
class Market:
    """A binary market as reported by one venue."""

    venue: Venue
    market_id: str
    title: str
    outcomes: list[Outcome]
    # Per-share taker fee, in [0, 1], applied on the *cost* side.
    taker_fee_bps: float = 0.0
    close_time: float | None = None
    fetched_at: float = field(default_factory=time.time)

    def outcome(self, side: Side) -> Outcome | None:
        for o in self.outcomes:
            if o.side == side:
                return o
        return None


@dataclass(frozen=True)
class EVOpportunity:
    """Result of scoring one (market, outcome) pair against a probability estimate."""

    venue: Venue
    market_id: str
    market_title: str
    outcome: Outcome
    fair_probability: float
    entry_price: float
    edge: float  # fair_probability - entry_price, before fees
    expected_value: float  # per $1 staked, after fees
    kelly_fraction: float


@dataclass
class OrderRequest:
    venue: Venue
    market_id: str
    outcome_id: str
    side: Side
    limit_price: float
    size_usd: float


@dataclass
class OrderResult:
    request: OrderRequest
    dry_run: bool
    accepted: bool
    venue_order_id: str | None
    filled_size_usd: float
    avg_price: float | None
    message: str
    submitted_at: float = field(default_factory=time.time)
