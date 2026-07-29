"""Pricing Engine: converts feature vectors into a fair-value estimate --
P(Up)/P(Down) for the underlying asset, a model-uncertainty estimate, and a
rolling fair-value history per market for downstream diagnostics/replay.

The model is a sequential Bayesian update: each tick's posterior becomes the
next tick's prior, exactly like `bayesian_update` below. Features are folded
in as two evidence clusters rather than five independent updates, because
several of them are reactions to the same underlying event (a BTC move that
shows up in distance-from-open, momentum, *and* the cross-market spread all
at once is one piece of evidence, not three) -- each cluster's combined
z-score is discounted before being converted to a likelihood ratio, so
correlated signals don't get double-counted into false confidence.

Swap `_cluster_evidence`/the weights in PricingConfig for a trained model
later without touching any other layer -- everything downstream only
depends on `FairValue`.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional

from trading_system.config import PricingConfig
from trading_system.models import FairValue, FeatureVector


def bayesian_update(prior_up: float, signal_probability_if_up: float, signal_probability_if_down: float) -> float:
    """P(Up | signal) via Bayes' rule, given P(signal | Up) and P(signal | Down)."""
    weighted_up = prior_up * signal_probability_if_up
    weighted_down = (1 - prior_up) * signal_probability_if_down
    denominator = weighted_up + weighted_down
    return weighted_up / denominator if denominator else prior_up


def _evidence_from_z(z: float, strength: float) -> tuple[float, float]:
    """Map a combined signal z-score to a (P(signal|Up), P(signal|Down))
    likelihood pair via tanh, symmetric around z=0 (no evidence)."""
    lean = math.tanh(z * strength)
    p_if_up = min(max(0.5 + 0.5 * lean, 0.001), 0.999)
    p_if_down = min(max(0.5 - 0.5 * lean, 0.001), 0.999)
    return p_if_up, p_if_down


class PricingEngine:
    def __init__(self, config: Optional[PricingConfig] = None, *, market_duration_s: float = 900.0, history_len: int = 200):
        self._config = config or PricingConfig()
        self._market_duration_s = market_duration_s
        self._history_len = history_len
        self._history: dict[str, Deque[FairValue]] = {}
        self._priors: dict[str, float] = {}

    def _price_signal_cluster_z(self, features: FeatureVector) -> float:
        w_distance, w_momentum, w_cross = self._config.price_signal_weights
        raw_z = w_distance * features.distance_from_open + w_momentum * features.momentum + w_cross * features.cross_market_zscore
        return raw_z * self._config.price_signal_discount

    def _orderflow_signal_cluster_z(self, features: FeatureVector) -> float:
        w_imbalance, w_flow = self._config.orderflow_signal_weights
        raw_z = w_imbalance * features.book_imbalance + w_flow * features.trade_flow
        return raw_z * self._config.orderflow_signal_discount

    def _bayesian_posterior(self, features: FeatureVector) -> float:
        prior = self._priors.get(features.market_id, 0.5)
        prior = 0.5 + (prior - 0.5) * self._config.prior_decay  # stale beliefs decay back toward uncertainty

        price_z = self._price_signal_cluster_z(features)
        p_up_a, p_down_a = _evidence_from_z(price_z, self._config.evidence_strength)
        posterior = bayesian_update(prior, p_up_a, p_down_a)

        flow_z = self._orderflow_signal_cluster_z(features)
        p_up_b, p_down_b = _evidence_from_z(flow_z, self._config.evidence_strength)
        posterior = bayesian_update(posterior, p_up_b, p_down_b)

        return min(max(posterior, 0.01), 0.99)

    def _uncertainty(self, features: FeatureVector, time_frac_elapsed: float) -> float:
        base = 0.5 * (1.0 - time_frac_elapsed)  # more uncertain early in the window
        vol_component = min(features.volatility * 50.0, 0.3)
        return round(min(max(base + vol_component, 0.01), 0.5), 4)

    def price(self, features: FeatureVector) -> FairValue:
        posterior_p_up = self._bayesian_posterior(features)

        time_frac_elapsed = 1.0 - min(max(features.time_remaining_s / self._market_duration_s, 0.0), 1.0)
        if features.distance_from_open > 0:
            directional_pull = 1.0
        elif features.distance_from_open < 0:
            directional_pull = 0.0
        else:
            directional_pull = 0.5
        # blend the Bayesian posterior with the "price hasn't got time to
        # reverse" pull as resolution approaches
        p_up = posterior_p_up * (1.0 - time_frac_elapsed) + directional_pull * time_frac_elapsed
        p_up = min(max(p_up, 0.01), 0.99)

        self._priors[features.market_id] = p_up

        fair_value = FairValue(
            market_id=features.market_id,
            timestamp=features.timestamp,
            p_up=p_up,
            p_down=1.0 - p_up,
            uncertainty=self._uncertainty(features, time_frac_elapsed),
        )
        history = self._history.setdefault(features.market_id, deque(maxlen=self._history_len))
        history.append(fair_value)
        return fair_value

    def history(self, market_id: str) -> tuple[FairValue, ...]:
        return tuple(self._history.get(market_id, ()))
