from tests.factories import NOW, make_book, make_market
from trading_system.config import DEFAULT_CONFIG, ExecutionConfig
from trading_system.execution_engine.execution import ExecutionEngine
from trading_system.models import (
    Asset,
    MarketSide,
    OrderLeg,
    OrderSide,
    OrderStatus,
    Position,
    PositionDecision,
    PositionDecisionKind,
    PriceTick,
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


def _seed_volatility(state: StateEngine, asset: Asset) -> None:
    for price in (100, 102.5, 99, 103, 97, 104, 96):
        state.on_price_tick(PriceTick(asset, price, NOW))


def test_reservation_price_blocks_chasing_when_already_heavily_long():
    # fair value 0.55, best ask 0.50 -- normally a clear buy. With a large
    # existing UP position and realistic volatility, the inventory-adjusted
    # reservation price (0.55 - 500*0.15*vol^2*1.0 ~= 0.33) falls below the
    # ask, so the engine should refuse to chase and fill nothing.
    state = StateEngine(DEFAULT_CONFIG, now=NOW)
    _seed_market(state, "BTC-UP-1", MarketSide.UP, bids=[(0.48, 1000)], asks=[(0.50, 1000)])
    _seed_volatility(state, Asset.BTC)
    state.positions["BTC-UP-1"] = Position("BTC-UP-1", size=500.0, avg_price=0.50)
    engine = ExecutionEngine(DEFAULT_CONFIG.execution, DEFAULT_CONFIG.fees)

    decision = PositionDecision(
        PositionDecisionKind.DIRECTIONAL,
        Asset.BTC,
        (OrderLeg("BTC-UP-1", OrderSide.BUY, 0.50, 20.0, win_probability=0.55),),
        "test",
    )
    result = engine.execute(decision, RiskDecision(True, "ok", 1.0), state)
    assert sum(f.size for f in result.fills) == 0.0


def test_reservation_price_allows_fill_when_flat():
    # same fair value, book, and volatility, but no existing inventory --
    # the reservation price sits right at fair value (0.55), well above the
    # 0.50 ask, so the fill should go through normally.
    state = StateEngine(DEFAULT_CONFIG, now=NOW)
    _seed_market(state, "BTC-UP-1", MarketSide.UP, bids=[(0.48, 1000)], asks=[(0.50, 1000)])
    _seed_volatility(state, Asset.BTC)
    engine = ExecutionEngine(DEFAULT_CONFIG.execution, DEFAULT_CONFIG.fees)

    decision = PositionDecision(
        PositionDecisionKind.DIRECTIONAL,
        Asset.BTC,
        (OrderLeg("BTC-UP-1", OrderSide.BUY, 0.50, 20.0, win_probability=0.55),),
        "test",
    )
    result = engine.execute(decision, RiskDecision(True, "ok", 1.0), state)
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
