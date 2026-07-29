"""Central configuration for the trading system scaffold.

All values are conservative defaults for a mock/simulated run and are meant
to be overridden (e.g. via env vars or a config file) in a real deployment.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureConfig:
    momentum_window: int = 10
    volatility_window: int = 20
    cross_market_window: int = 50  # ticks of history used for the cross-market spread z-score


@dataclass(frozen=True)
class PricingConfig:
    # price-signal cluster: distance_from_open, momentum, cross_market_zscore --
    # all react to the same underlying spot move, so their combined
    # contribution is discounted to avoid treating one event as three
    # independent confirmations
    price_signal_weights: tuple[float, float, float] = (150.0, 80.0, 0.6)
    price_signal_discount: float = 0.6
    # orderflow cluster: book_imbalance, trade_flow -- correlated with each
    # other but a largely independent evidence source from the spot price
    orderflow_signal_weights: tuple[float, float] = (1.5, 1.0)
    orderflow_signal_discount: float = 0.85
    evidence_strength: float = 1.0  # scales the z->likelihood mapping (tanh)
    prior_decay: float = 0.98  # per-tick pull of the carried-forward prior back toward 0.5


@dataclass(frozen=True)
class FeeConfig:
    taker_fee_bps: float = 20.0  # 0.20%
    maker_fee_bps: float = 0.0
    safety_buffer_bps: float = 15.0


@dataclass(frozen=True)
class OpportunityConfig:
    min_directional_edge: float = 0.03  # min net edge (probability terms) to act
    min_pair_arb_edge: float = 0.01
    min_cross_market_zscore: float = 1.5  # standard deviations from the spread's own rolling mean
    cross_market_edge_discount: float = 0.5  # z-score corroboration justifies acting on a smaller raw edge than min_directional_edge alone
    default_clip_size: float = 50.0  # shares


@dataclass(frozen=True)
class RiskConfig:
    max_size_per_market: float = 200.0
    max_exposure_per_asset: float = 500.0
    max_open_markets: float = 20
    max_drawdown_pct: float = 0.15
    max_correlated_exposure: float = 600.0
    stale_data_max_age_s: float = 5.0
    kelly_fraction: float = 0.25  # fraction of full Kelly used to cap position size


@dataclass(frozen=True)
class ExecutionConfig:
    max_child_order_size: float = 25.0  # size above which orders are sliced
    order_timeout_s: float = 3.0  # cancel/replace resting orders after this
    urgent_edge_threshold: float = 0.08  # above this edge, take liquidity
    risk_aversion: float = 0.15  # gamma in the inventory-adjusted reservation price


@dataclass(frozen=True)
class SystemConfig:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    opportunity: OpportunityConfig = field(default_factory=OpportunityConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    starting_collateral: float = 10_000.0
    market_duration_s: float = 900.0  # 15-minute UP/DOWN markets, matching Polymarket's short-dated crypto markets


DEFAULT_CONFIG = SystemConfig()
