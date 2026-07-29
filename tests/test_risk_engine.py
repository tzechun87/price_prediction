import time

import pytest

from trading_system.config import DEFAULT_CONFIG, RiskConfig
from trading_system.data_gateway.gateway import DataGateway
from trading_system.data_gateway.mock_source import MockDataSource
from trading_system.models import Asset, OrderLeg, OrderSide, PositionDecision, PositionDecisionKind
from trading_system.risk_engine.risk import RiskEngine, fractional_kelly_size
from trading_system.state_engine.state import StateEngine


def _healthy_gateway() -> DataGateway:
    # marks the gateway as having just received data, without running the
    # mock source's stream (data-health is measured on wall-clock recency)
    gateway = DataGateway(MockDataSource(seed=1))
    gateway._last_received_wall = time.monotonic()
    return gateway


def _decision(size: float, price: float = 0.5) -> PositionDecision:
    return PositionDecision(
        kind=PositionDecisionKind.DIRECTIONAL,
        asset=Asset.BTC,
        legs=(OrderLeg("BTC-UP-1", OrderSide.BUY, price, size),),
        rationale="test",
    )


def test_no_trade_always_approved():
    state = StateEngine(DEFAULT_CONFIG)
    risk = RiskEngine(DEFAULT_CONFIG.risk, DEFAULT_CONFIG.starting_collateral)
    decision = PositionDecision(PositionDecisionKind.NO_TRADE, Asset.BTC, (), "no-op")
    result = risk.evaluate(decision, state, _healthy_gateway())
    assert result.approved


def test_rejects_when_data_unhealthy():
    state = StateEngine(DEFAULT_CONFIG)
    risk = RiskEngine(DEFAULT_CONFIG.risk, DEFAULT_CONFIG.starting_collateral)
    stale_gateway = DataGateway(MockDataSource(seed=1))  # never received an event
    result = risk.evaluate(_decision(10.0), state, stale_gateway)
    assert not result.approved
    assert "data health" in result.reason


def test_scales_down_at_market_limit():
    config = RiskConfig(max_size_per_market=100.0, max_exposure_per_asset=10_000.0, max_correlated_exposure=10_000.0)
    state = StateEngine(DEFAULT_CONFIG)
    risk = RiskEngine(config, DEFAULT_CONFIG.starting_collateral)

    result = risk.evaluate(_decision(size=300.0, price=0.5), state, _healthy_gateway())
    assert result.approved
    assert 0 < result.size_scale < 1.0
    # 300 * 0.5 = 150 notional requested against a 100 market cap
    assert abs(result.size_scale - (100.0 / 150.0)) < 1e-6


def test_kill_switch_trips_on_drawdown_and_blocks_future_trades():
    config = RiskConfig(max_drawdown_pct=0.10)
    state = StateEngine(DEFAULT_CONFIG)
    state.realized_pnl = -DEFAULT_CONFIG.starting_collateral * 0.20  # 20% drawdown
    risk = RiskEngine(config, DEFAULT_CONFIG.starting_collateral)

    result = risk.evaluate(_decision(10.0), state, _healthy_gateway())
    assert not result.approved
    assert risk.kill_switch_engaged

    second = risk.evaluate(_decision(10.0), state, _healthy_gateway())
    assert not second.approved
    assert "kill switch" in second.reason


def test_fractional_kelly_size_matches_reference_example():
    # win_probability=0.60, entry_price=0.49, kelly_fraction=0.25
    # net_odds = 0.51/0.49 = 1.040816
    # full_kelly = (1.040816*0.60 - 0.40) / 1.040816 = 0.215686
    # fractional = 0.215686 * 0.25 = 0.053922
    size = fractional_kelly_size(win_probability=0.60, entry_price=0.49, kelly_fraction=0.25)
    assert abs(size - 0.053922) < 1e-4


def test_fractional_kelly_size_rejects_invalid_entry_price():
    with pytest.raises(ValueError):
        fractional_kelly_size(win_probability=0.6, entry_price=1.5)


def test_fractional_kelly_size_floors_at_zero_for_negative_edge():
    # win_probability well below what entry_price implies -> no size
    size = fractional_kelly_size(win_probability=0.2, entry_price=0.5, kelly_fraction=0.25)
    assert size == 0.0


def test_kelly_cap_scales_down_a_leg_with_thin_edge():
    # generous market/asset/correlation limits so only Kelly binds
    config = RiskConfig(max_size_per_market=1_000_000.0, max_exposure_per_asset=1_000_000.0, max_correlated_exposure=1_000_000.0)
    state = StateEngine(DEFAULT_CONFIG)
    state.available_collateral = 1_000.0
    risk = RiskEngine(config, starting_collateral=1_000.0)

    decision = PositionDecision(
        kind=PositionDecisionKind.DIRECTIONAL,
        asset=Asset.BTC,
        legs=(OrderLeg("BTC-UP-1", OrderSide.BUY, reference_price=0.49, size=1_000.0, win_probability=0.60),),
        rationale="thin edge, large size",
    )
    result = risk.evaluate(decision, state, _healthy_gateway())
    assert result.approved
    assert 0 < result.size_scale < 1.0

    kelly_notional_cap = fractional_kelly_size(0.60, 0.49, config.kelly_fraction) * state.available_collateral
    expected_scale = min(kelly_notional_cap / (0.49 * 1_000.0), 1.0)
    assert abs(result.size_scale - expected_scale) < 1e-6


def test_exit_only_decision_does_not_consume_risk_budget():
    state = StateEngine(DEFAULT_CONFIG)
    risk = RiskEngine(DEFAULT_CONFIG.risk, DEFAULT_CONFIG.starting_collateral)
    decision = PositionDecision(
        kind=PositionDecisionKind.ROTATION,
        asset=Asset.BTC,
        legs=(OrderLeg("BTC-UP-1", OrderSide.SELL, 0.5, 1_000_000.0),),
        rationale="exit",
    )
    result = risk.evaluate(decision, state, _healthy_gateway())
    assert result.approved
