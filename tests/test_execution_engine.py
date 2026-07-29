from tests.factories import make_book, make_market
from trading_system.config import DEFAULT_CONFIG, ExecutionConfig
from trading_system.execution_engine.execution import ExecutionEngine
from trading_system.models import (
    Asset,
    MarketSide,
    OrderLeg,
    OrderSide,
    OrderStatus,
    PositionDecision,
    PositionDecisionKind,
    RiskDecision,
)
from trading_system.state_engine.state import StateEngine


def _seed_market(state: StateEngine, market_id: str, side: MarketSide, bids, asks) -> None:
    market = make_market(asset=Asset.BTC, side=side, market_id=market_id, paired_market_id="other")
    state.on_market_event(market)
    state.on_order_book(make_book(market_id, bids, asks))


def test_slices_large_orders_into_child_orders():
    state = StateEngine(DEFAULT_CONFIG)
    _seed_market(state, "BTC-UP-1", MarketSide.UP, bids=[(0.48, 1000)], asks=[(0.52, 1000)])
    config = ExecutionConfig(max_child_order_size=10.0)
    engine = ExecutionEngine(config, DEFAULT_CONFIG.fees)

    decision = PositionDecision(
        PositionDecisionKind.DIRECTIONAL, Asset.BTC, (OrderLeg("BTC-UP-1", OrderSide.BUY, 0.52, 25.0),), "test"
    )
    result = engine.execute(decision, RiskDecision(True, "ok", 1.0), state)
    assert len(result.orders) == 3  # 10 + 10 + 5
    assert sum(o.filled_size for o in result.orders) == 25.0


def test_maker_order_cancel_replaces_as_taker_when_book_too_thin():
    state = StateEngine(DEFAULT_CONFIG)
    # best level only has 5 shares; a 20-share maker attempt should get
    # cancelled and replaced with a taker order that walks deeper
    _seed_market(state, "BTC-UP-1", MarketSide.UP, bids=[(0.48, 1000)], asks=[(0.52, 5), (0.54, 100)])
    engine = ExecutionEngine(DEFAULT_CONFIG.execution, DEFAULT_CONFIG.fees)

    decision = PositionDecision(
        PositionDecisionKind.DIRECTIONAL, Asset.BTC, (OrderLeg("BTC-UP-1", OrderSide.BUY, 0.52, 20.0),), "test"
    )
    result = engine.execute(decision, RiskDecision(True, "ok", 1.0), state)
    statuses = [o.status for o in result.orders]
    assert OrderStatus.PARTIALLY_FILLED in statuses  # the maker leg only caught 5 of 20 at top-of-book
    assert len(result.orders) == 2  # maker attempt + taker replacement for the remainder
    assert sum(f.size for f in result.fills) == 20.0


def test_second_leg_recovery_unwinds_imbalanced_hedge():
    state = StateEngine(DEFAULT_CONFIG)
    _seed_market(state, "BTC-UP-1", MarketSide.UP, bids=[(0.48, 1000)], asks=[(0.50, 1000)])
    # DOWN leg has almost no liquidity, so it will fill far less than the UP leg
    _seed_market(state, "BTC-DOWN-1", MarketSide.DOWN, bids=[(0.48, 1000)], asks=[(0.50, 2)])
    engine = ExecutionEngine(DEFAULT_CONFIG.execution, DEFAULT_CONFIG.fees)

    decision = PositionDecision(
        PositionDecisionKind.HEDGED,
        Asset.BTC,
        (
            OrderLeg("BTC-UP-1", OrderSide.BUY, 0.50, 50.0),
            OrderLeg("BTC-DOWN-1", OrderSide.BUY, 0.50, 50.0),
        ),
        "pair arb",
    )
    result = engine.execute(decision, RiskDecision(True, "ok", 1.0), state)
    assert result.recovered
    # the UP position should have been unwound back down close to the DOWN fill size
    up_position = state.positions.get("BTC-UP-1")
    down_position = state.positions.get("BTC-DOWN-1")
    assert up_position is not None and down_position is not None
    assert abs(up_position.size - down_position.size) < 1.0
