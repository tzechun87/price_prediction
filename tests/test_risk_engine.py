import time

from trading_system.config import DEFAULT_CONFIG, RiskConfig
from trading_system.data_gateway.gateway import DataGateway
from trading_system.data_gateway.mock_source import MockDataSource
from trading_system.models import Asset, OrderLeg, OrderSide, PositionDecision, PositionDecisionKind
from trading_system.risk_engine.risk import RiskEngine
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
