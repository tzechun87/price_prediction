from tests.factories import NOW
from trading_system.config import PricingConfig
from trading_system.models import FeatureVector
from trading_system.pricing_engine.pricing import PricingEngine, bayesian_update


def test_bayesian_update_matches_reference_example():
    # prior 43%, evidence 66%-if-up / 39%-if-down
    # weighted_up = 0.43*0.66 = 0.2838, weighted_down = 0.57*0.39 = 0.2223
    # posterior = 0.2838 / (0.2838 + 0.2223) = 0.560759...
    posterior = bayesian_update(prior_up=0.43, signal_probability_if_up=0.66, signal_probability_if_down=0.39)
    assert abs(posterior - 0.560759) < 0.0001


def test_bayesian_update_no_evidence_is_a_no_op():
    posterior = bayesian_update(prior_up=0.43, signal_probability_if_up=0.5, signal_probability_if_down=0.5)
    assert abs(posterior - 0.43) < 1e-9


def _features(**overrides) -> FeatureVector:
    base = dict(
        market_id="BTC-UP-1",
        timestamp=NOW,
        momentum=0.0,
        volatility=0.001,
        distance_from_open=0.0,
        book_imbalance=0.0,
        trade_flow=0.0,
        cross_market_spread=0.0,
        cross_market_zscore=0.0,
        time_remaining_s=850.0,  # near the start of a 900s market
    )
    base.update(overrides)
    return FeatureVector(**base)


def test_strong_positive_signal_pushes_fair_value_above_half():
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    fv = engine.price(_features(distance_from_open=0.01, momentum=0.01, book_imbalance=0.5, trade_flow=0.5))
    assert fv.p_up > 0.5


def test_no_signal_stays_near_half():
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    fv = engine.price(_features())
    assert abs(fv.p_up - 0.5) < 0.05


def test_posterior_carries_forward_as_next_prior():
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    first = engine.price(_features(distance_from_open=0.008, momentum=0.006))
    second = engine.price(_features(distance_from_open=0.0, momentum=0.0))
    # with no new evidence on the second tick, the result should sit between
    # the decayed prior and 0.5, not snap straight back to 0.5
    assert 0.5 < second.p_up < first.p_up
