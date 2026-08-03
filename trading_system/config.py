"""Central configuration for the trading system scaffold.

All values are conservative defaults for a mock/simulated run and are meant
to be overridden (e.g. via env vars or a config file) in a real deployment.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureConfig:
    momentum_window: int = 10  # used only for the cross-asset momentum comparison, not for pricing
    volatility_window: int = 300  # 5 minutes of 1-second returns -- realized vol for option pricing needs a stable trailing estimate, not a 20-tick proxy
    cross_market_window: int = 50  # ticks of history used for the cross-market spread z-score


@dataclass(frozen=True)
class PricingConfig:
    """Zero-drift digital-option pricing: P(up) = Phi(ln(S/K) / (sigma * sqrt(tau))),
    sigma estimated from trailing realized per-second log-return volatility.
    A 5-minute BTC move is close to a martingale, so momentum/RSI/MACD-style
    indicators carry ~no directional information here -- fair value comes
    from how much the contract *should* move given realized vol, not from
    guessing direction.
    """

    # A near-zero floor here is a bug, not a safety net: during the brief
    # cold-start window before enough ticks exist for a real vol estimate,
    # `features.volatility` reads 0.0, and dividing by a near-zero sigma
    # manufactures near-100% confidence from a single noise-sized price gap
    # -- the exact overconfidence failure mode this model was built to
    # avoid. The floor should be a plausible prior for short-dated crypto
    # (comparable to typical realized vol), not a division-by-zero guard.
    min_volatility_floor: float = 3e-4
    min_time_remaining_s: float = 1.0  # floor on tau so sigma*sqrt(tau) never hits exactly zero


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
