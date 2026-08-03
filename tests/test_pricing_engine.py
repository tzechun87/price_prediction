from tests.factories import NOW
from trading_system.config import PricingConfig
from trading_system.models import FeatureVector
from trading_system.pricing_engine.pricing import PricingEngine, bayesian_update, digital_option_p_up, implied_volatility


def test_bayesian_update_matches_reference_example():
    # prior 43%, evidence 66%-if-up / 39%-if-down
    # weighted_up = 0.43*0.66 = 0.2838, weighted_down = 0.57*0.39 = 0.2223
    # posterior = 0.2838 / (0.2838 + 0.2223) = 0.560759...
    posterior = bayesian_update(prior_up=0.43, signal_probability_if_up=0.66, signal_probability_if_down=0.39)
    assert abs(posterior - 0.560759) < 0.0001


def test_bayesian_update_no_evidence_is_a_no_op():
    posterior = bayesian_update(prior_up=0.43, signal_probability_if_up=0.5, signal_probability_if_down=0.5)
    assert abs(posterior - 0.43) < 1e-9


def test_digital_option_p_up_at_the_money_is_a_coin_flip():
    # spot == strike -> ln(S/K) == 0 -> Phi(0) == 0.5 regardless of vol/time
    p_up = digital_option_p_up(spot=100.0, strike=100.0, sigma_per_second=0.001, seconds_remaining=300.0)
    assert abs(p_up - 0.5) < 1e-9


def test_digital_option_p_up_favors_side_already_ahead():
    p_up = digital_option_p_up(spot=101.0, strike=100.0, sigma_per_second=0.001, seconds_remaining=300.0)
    assert p_up > 0.5


def test_digital_option_p_up_saturates_as_time_runs_out():
    # far from strike with almost no time left -- outcome is essentially decided
    p_up_far_from_expiry = digital_option_p_up(spot=101.0, strike=100.0, sigma_per_second=0.001, seconds_remaining=300.0)
    p_up_near_expiry = digital_option_p_up(spot=101.0, strike=100.0, sigma_per_second=0.001, seconds_remaining=1.0)
    assert p_up_near_expiry > p_up_far_from_expiry
    assert p_up_near_expiry > 0.99


def test_digital_option_p_up_lower_vol_increases_confidence_for_the_leading_side():
    # same spot/strike/time, but less realized vol -> less chance of reverting
    # -> more confident in the side already ahead
    low_vol = digital_option_p_up(spot=101.0, strike=100.0, sigma_per_second=0.0005, seconds_remaining=300.0)
    high_vol = digital_option_p_up(spot=101.0, strike=100.0, sigma_per_second=0.003, seconds_remaining=300.0)
    assert low_vol > high_vol


def test_implied_volatility_round_trips_through_digital_option_p_up():
    spot, strike, tau, sigma = 101.0, 100.0, 300.0, 0.001
    p_up = digital_option_p_up(spot, strike, sigma, tau)
    recovered = implied_volatility(spot, strike, tau, p_up)
    assert recovered is not None
    assert abs(recovered - sigma) < 1e-9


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
        time_remaining_s=300.0,
        spot_price=100.0,
        strike_price=100.0,
    )
    base.update(overrides)
    return FeatureVector(**base)


def test_pricing_engine_at_the_money_is_near_half():
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    fv = engine.price(_features())
    assert abs(fv.p_up - 0.5) < 1e-6


def test_pricing_engine_favors_side_spot_has_moved_toward():
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    fv = engine.price(_features(spot_price=101.0))
    assert fv.p_up > 0.5
    assert fv.p_down < 0.5
    assert abs(fv.p_up + fv.p_down - 1.0) < 1e-9


def test_pricing_engine_ignores_momentum_and_orderflow_features():
    # the whole point of the rewrite: a 5-minute BTC window is close to a
    # martingale, so momentum/book-imbalance/trade-flow shouldn't move fair
    # value at all -- only spot, strike, realized vol, and time remaining do
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    baseline = engine.price(_features())
    with_indicators = engine.price(_features(momentum=0.05, book_imbalance=0.9, trade_flow=-0.9, cross_market_zscore=3.0))
    assert baseline.p_up == with_indicators.p_up


def test_pricing_engine_uncertainty_peaks_at_the_money():
    engine = PricingEngine(PricingConfig(), market_duration_s=900.0)
    at_money = engine.price(_features(spot_price=100.0))
    away_from_money = engine.price(_features(spot_price=105.0, market_id="BTC-UP-2"))
    assert at_money.uncertainty > away_from_money.uncertainty
