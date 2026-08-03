"""Shared data models used across every layer of the trading system."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class Asset(str, Enum):
    BTC = "BTC"
    ETH = "ETH"
    SOL = "SOL"


class MarketSide(str, Enum):
    UP = "UP"
    DOWN = "DOWN"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MAKER = "MAKER"  # resting limit order
    TAKER = "TAKER"  # crosses the spread / market order


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class MarketStatus(str, Enum):
    OPEN = "OPEN"
    CLOSING = "CLOSING"  # inside the final window before resolution
    RESOLVED = "RESOLVED"


class OpportunityKind(str, Enum):
    DIRECTIONAL = "DIRECTIONAL"
    PAIR_ARBITRAGE = "PAIR_ARBITRAGE"
    CROSS_MARKET_ANOMALY = "CROSS_MARKET_ANOMALY"


class PositionDecisionKind(str, Enum):
    DIRECTIONAL = "DIRECTIONAL"
    HEDGED = "HEDGED"
    TEMPORAL_ARB = "TEMPORAL_ARB"
    ROTATION = "ROTATION"
    NO_TRADE = "NO_TRADE"


@dataclass(frozen=True)
class PriceTick:
    asset: Asset
    price: float
    timestamp: datetime
    source: str = "mock"


@dataclass(frozen=True)
class OrderBookLevel:
    price: float
    size: float


@dataclass(frozen=True)
class OrderBookSnapshot:
    market_id: str
    timestamp: datetime
    bids: tuple[OrderBookLevel, ...]  # best bid first, descending price
    asks: tuple[OrderBookLevel, ...]  # best ask first, ascending price

    @property
    def best_bid(self) -> Optional[OrderBookLevel]:
        return self.bids[0] if self.bids else None

    @property
    def best_ask(self) -> Optional[OrderBookLevel]:
        return self.asks[0] if self.asks else None


@dataclass(frozen=True)
class Trade:
    market_id: str
    price: float
    size: float
    side: OrderSide  # aggressor side
    timestamp: datetime


@dataclass
class Market:
    market_id: str
    asset: Asset
    side: MarketSide  # this market pays out on UP or DOWN of `asset`
    opening_price: float
    open_time: datetime
    resolution_time: datetime
    status: MarketStatus = MarketStatus.OPEN
    paired_market_id: Optional[str] = None  # the complementary UP/DOWN market


@dataclass
class Order:
    order_id: str
    market_id: str
    side: OrderSide
    order_type: OrderType
    price: float
    size: float
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    filled_size: float = 0.0
    parent_id: Optional[str] = None  # set on sliced child orders


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    market_id: str
    side: OrderSide
    price: float
    size: float
    fee: float
    timestamp: datetime


@dataclass
class Position:
    market_id: str
    size: float = 0.0  # signed: positive = long UP-side shares
    avg_price: float = 0.0

    def apply_fill(self, fill: Fill) -> None:
        signed = fill.size if fill.side == OrderSide.BUY else -fill.size
        new_size = self.size + signed
        if signed > 0 and self.size >= 0:
            total_cost = self.avg_price * self.size + fill.price * fill.size
            self.avg_price = total_cost / new_size if new_size else 0.0
        self.size = new_size


@dataclass(frozen=True)
class FeatureVector:
    market_id: str
    timestamp: datetime
    momentum: float
    volatility: float  # trailing realized per-second volatility of log returns (5-15min window)
    distance_from_open: float
    book_imbalance: float
    trade_flow: float
    cross_market_spread: float
    cross_market_zscore: float  # cross_market_spread normalized by its own rolling mean/stdev
    time_remaining_s: float
    spot_price: float  # S: current underlying price
    strike_price: float  # K: this market's window-open strike (Market.opening_price)


@dataclass(frozen=True)
class FairValue:
    market_id: str
    timestamp: datetime
    p_up: float
    p_down: float
    uncertainty: float


@dataclass(frozen=True)
class Opportunity:
    opportunity_id: str
    market_id: str
    kind: OpportunityKind
    edge: float  # net expected edge after fees/slippage/buffer, as a probability delta
    side: OrderSide
    size: float
    vwap_price: float  # per-leg price, or combined cost for multi-leg opportunities
    fees: float
    slippage: float
    safety_buffer: float
    details: str = ""
    legs: tuple["OrderLeg", ...] = ()  # populated for multi-market opportunities (e.g. pair arbitrage)
    fair_probability: float = 0.0  # the pricing model's P(this side wins); feeds Kelly sizing downstream
    realized_volatility: float = 0.0  # trailing realized per-second vol used to compute fair_probability
    implied_volatility: Optional[float] = None  # sigma implied by the book's own price, for the vol-mispricing diagnostic


@dataclass(frozen=True)
class OrderLeg:
    market_id: str
    side: OrderSide
    reference_price: float  # indicative price from the opportunity scan; execution re-derives the live price
    size: float
    win_probability: Optional[float] = None  # fair P(this side wins); None for exit/hedge legs (no Kelly/reservation gating)


@dataclass(frozen=True)
class PositionDecision:
    kind: PositionDecisionKind
    asset: Asset
    legs: tuple[OrderLeg, ...]
    rationale: str


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str
    size_scale: float = 1.0  # multiply every leg's size by this factor (0..1)
