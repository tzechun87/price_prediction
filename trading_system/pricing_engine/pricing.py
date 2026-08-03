"""Pricing Engine: prices each market as a zero-drift digital option.

    P(up) = Phi( ln(S/K) / (sigma * sqrt(tau)) )

S = current spot (`features.spot_price`), K = the window-open strike
(`features.strike_price`), tau = seconds remaining, sigma = trailing
realized per-second volatility of log returns (`features.volatility`).

A 5-minute BTC window is close to a martingale: momentum/RSI/MACD-style
indicators computed off the same underlying series carry ~no directional
information at this horizon, and stacking several of them just counts one
noisy signal multiple times ("convergence" across lagged transforms of the
same price series isn't five confirmations, it's one). This model doesn't
try to predict direction -- it prices the contract off how much movement is
actually plausible given realized vol, exactly like pricing a short-dated
binary option. As tau -> 0, sigma*sqrt(tau) -> 0 and the formula saturates
p_up to 0 or 1 on its own -- no separate "price can't reverse near
resolution" hack needed.

`bayesian_update()` is kept as a general-purpose, independently useful
utility (unit-tested against a worked example) but is no longer part of the
main fair-value path -- see git history for the momentum/orderflow model
this replaced, and why it didn't hold up on a near-martingale horizon.
"""
from __future__ import annotations

import math
from collections import deque
from statistics import NormalDist
from typing import Deque, Optional

from trading_system.config import PricingConfig
from trading_system.models import FairValue, FeatureVector

_NORMAL = NormalDist()


def bayesian_update(prior_up: float, signal_probability_if_up: float, signal_probability_if_down: float) -> float:
    """P(Up | signal) via Bayes' rule, given P(signal | Up) and P(signal | Down)."""
    weighted_up = prior_up * signal_probability_if_up
    weighted_down = (1 - prior_up) * signal_probability_if_down
    denominator = weighted_up + weighted_down
    return weighted_up / denominator if denominator else prior_up


def digital_option_p_up(spot: float, strike: float, sigma_per_second: float, seconds_remaining: float) -> float:
    """Zero-drift lognormal fair value for a binary that pays out if the
    underlying finishes above `strike`: Phi(ln(S/K) / (sigma*sqrt(tau)))."""
    if spot <= 0 or strike <= 0:
        return 0.5
    sigma_total = sigma_per_second * math.sqrt(max(seconds_remaining, 0.0))
    if sigma_total <= 0:
        # no time or vol left to move the outcome -- already decided
        return 1.0 if spot > strike else (0.0 if spot < strike else 0.5)
    z = math.log(spot / strike) / sigma_total
    z = max(min(z, 40.0), -40.0)  # NormalDist.cdf saturates to 0/1 long before this; guards float overflow
    return _NORMAL.cdf(z)


def implied_volatility(spot: float, strike: float, seconds_remaining: float, book_probability: float) -> Optional[float]:
    """Invert the pricing formula: the sigma_per_second that would make the
    model agree with the book's price. Comparing this to realized vol is
    the vol-mispricing check -- when realized vol is below what the book
    implies, the side price has already drifted toward is underpriced."""
    if spot <= 0 or strike <= 0 or seconds_remaining <= 0:
        return None
    book_probability = min(max(book_probability, 1e-6), 1 - 1e-6)
    z = _NORMAL.inv_cdf(book_probability)
    if z == 0:
        return None  # book is pricing exactly 50/50 -- no implied vol to solve for
    sigma_total = math.log(spot / strike) / z
    if sigma_total <= 0:
        return None  # book's price is on the "wrong" side of spot/strike for this formula to invert cleanly
    return sigma_total / math.sqrt(seconds_remaining)


class PricingEngine:
    def __init__(self, config: Optional[PricingConfig] = None, *, market_duration_s: float = 900.0, history_len: int = 200):
        self._config = config or PricingConfig()
        self._market_duration_s = market_duration_s
        self._history_len = history_len
        self._history: dict[str, Deque[FairValue]] = {}

    def _uncertainty(self, p_up: float) -> float:
        # Bernoulli variance: maximal at p_up=0.5 (a true coin flip), falls
        # toward 0 as the contract becomes effectively decided
        return round(min(max(4.0 * p_up * (1.0 - p_up), 0.01), 0.99), 4)

    def price(self, features: FeatureVector) -> FairValue:
        sigma = max(features.volatility, self._config.min_volatility_floor)
        tau = max(features.time_remaining_s, self._config.min_time_remaining_s)
        p_up = digital_option_p_up(features.spot_price, features.strike_price, sigma, tau)
        p_up = min(max(p_up, 0.001), 0.999)

        fair_value = FairValue(
            market_id=features.market_id,
            timestamp=features.timestamp,
            p_up=p_up,
            p_down=1.0 - p_up,
            uncertainty=self._uncertainty(p_up),
        )
        history = self._history.setdefault(features.market_id, deque(maxlen=self._history_len))
        history.append(fair_value)
        return fair_value

    def history(self, market_id: str) -> tuple[FairValue, ...]:
        return tuple(self._history.get(market_id, ()))
