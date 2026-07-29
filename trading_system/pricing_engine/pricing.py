"""Pricing Engine: converts feature vectors into a fair-value estimate --
P(Up)/P(Down) for the underlying asset, a model-uncertainty estimate, and a
rolling fair-value history per market for downstream diagnostics/replay.

The model here is a small hand-weighted logistic blend, deliberately simple
so the scaffold has *something* real driving decisions end-to-end. Swap
`_logistic` (and the uncertainty estimate) for a trained model later without
touching any other layer -- everything downstream only depends on
`FairValue`.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque

from trading_system.models import FairValue, FeatureVector

_WEIGHTS = {
    # distance/momentum/cross-spread are fractional returns (e.g. 0.005 =
    # 0.5%); book_imbalance and trade_flow are already normalized to
    # [-1, 1], so their weights operate on a very different scale.
    "distance_from_open": 150.0,
    "momentum": 80.0,
    "book_imbalance": 1.5,
    "trade_flow": 1.0,
    "cross_market_spread": 60.0,
}


class PricingEngine:
    def __init__(self, *, market_duration_s: float = 900.0, history_len: int = 200):
        self._market_duration_s = market_duration_s
        self._history_len = history_len
        self._history: dict[str, Deque[FairValue]] = {}

    def _logistic(self, features: FeatureVector) -> float:
        z = (
            _WEIGHTS["distance_from_open"] * features.distance_from_open
            + _WEIGHTS["momentum"] * features.momentum
            + _WEIGHTS["book_imbalance"] * features.book_imbalance
            + _WEIGHTS["trade_flow"] * features.trade_flow
            + _WEIGHTS["cross_market_spread"] * features.cross_market_spread
        )
        z = max(min(z, 6.0), -6.0)
        return 1.0 / (1.0 + math.exp(-z))

    def _uncertainty(self, features: FeatureVector, time_frac_elapsed: float) -> float:
        base = 0.5 * (1.0 - time_frac_elapsed)  # more uncertain early in the window
        vol_component = min(features.volatility * 50.0, 0.3)
        return round(min(max(base + vol_component, 0.01), 0.5), 4)

    def price(self, features: FeatureVector) -> FairValue:
        raw_p_up = self._logistic(features)

        time_frac_elapsed = 1.0 - min(max(features.time_remaining_s / self._market_duration_s, 0.0), 1.0)
        if features.distance_from_open > 0:
            directional_pull = 1.0
        elif features.distance_from_open < 0:
            directional_pull = 0.0
        else:
            directional_pull = 0.5
        # blend the microstructure-driven estimate with the "price hasn't
        # got time to reverse" pull as resolution approaches
        p_up = raw_p_up * (1.0 - time_frac_elapsed) + directional_pull * time_frac_elapsed
        p_up = min(max(p_up, 0.01), 0.99)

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
