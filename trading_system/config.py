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


@dataclass(frozen=True)
class FeeConfig:
    taker_fee_bps: float = 20.0  # 0.20%
    maker_fee_bps: float = 0.0
    safety_buffer_bps: float = 15.0


@dataclass(frozen=True)
class OpportunityConfig:
    min_directional_edge: float = 0.03  # min net edge (probability terms) to act
    min_pair_arb_edge: float = 0.01
    min_cross_market_anomaly: float = 0.008
    default_clip_size: float = 50.0  # shares


@dataclass(frozen=True)
class RiskConfig:
    max_size_per_market: float = 200.0
    max_exposure_per_asset: float = 500.0
    max_open_markets: float = 20
    max_drawdown_pct: float = 0.15
    max_correlated_exposure: float = 600.0
    stale_data_max_age_s: float = 5.0


@dataclass(frozen=True)
class ExecutionConfig:
    max_child_order_size: float = 25.0  # size above which orders are sliced
    order_timeout_s: float = 3.0  # cancel/replace resting orders after this
    urgent_edge_threshold: float = 0.08  # above this edge, take liquidity


@dataclass(frozen=True)
class SystemConfig:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    fees: FeeConfig = field(default_factory=FeeConfig)
    opportunity: OpportunityConfig = field(default_factory=OpportunityConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    starting_collateral: float = 10_000.0
    market_duration_s: float = 900.0  # 15-minute UP/DOWN markets, matching Polymarket's short-dated crypto markets


DEFAULT_CONFIG = SystemConfig()
