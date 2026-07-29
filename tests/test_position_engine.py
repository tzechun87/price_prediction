from tests.factories import NOW, make_book, make_market
from trading_system.models import (
    Asset,
    MarketSide,
    Opportunity,
    OpportunityKind,
    OrderLeg,
    OrderSide,
    Position,
    PositionDecisionKind,
)
from trading_system.position_engine.positions import PositionEngine
from trading_system.state_engine.state import MarketView


def _view(market_id, side, time_remaining_s=600.0, position=None, book=None) -> MarketView:
    market = make_market(asset=Asset.BTC, side=side, market_id=market_id, paired_market_id="other")
    return MarketView(
        market=market,
        paired_market=None,
        order_book=book,
        paired_order_book=None,
        price_history=(),
        trade_history=(),
        position=position or Position(market_id),
        time_remaining_s=time_remaining_s,
    )


def test_no_trade_when_no_opportunities():
    up_view = _view("BTC-UP-1", MarketSide.UP)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN)
    decision = PositionEngine().decide(Asset.BTC, [], up_view, down_view)
    assert decision.kind == PositionDecisionKind.NO_TRADE


def test_pair_arbitrage_opportunity_maps_to_hedged():
    up_view = _view("BTC-UP-1", MarketSide.UP)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN)
    opp = Opportunity(
        "opp-1", "BTC-UP-1", OpportunityKind.PAIR_ARBITRAGE, edge=0.02, side=OrderSide.BUY, size=50.0,
        vwap_price=0.95, fees=0.01, slippage=0.0, safety_buffer=0.01,
        legs=(OrderLeg("BTC-UP-1", OrderSide.BUY, 0.46, 50.0), OrderLeg("BTC-DOWN-1", OrderSide.BUY, 0.46, 50.0)),
    )
    decision = PositionEngine().decide(Asset.BTC, [opp], up_view, down_view)
    assert decision.kind == PositionDecisionKind.HEDGED
    assert len(decision.legs) == 2


def test_cross_market_anomaly_maps_to_temporal_arb():
    up_view = _view("BTC-UP-1", MarketSide.UP)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN)
    opp = Opportunity(
        "opp-1", "BTC-UP-1", OpportunityKind.CROSS_MARKET_ANOMALY, edge=0.02, side=OrderSide.BUY, size=50.0,
        vwap_price=0.5, fees=0.01, slippage=0.0, safety_buffer=0.01,
    )
    decision = PositionEngine().decide(Asset.BTC, [opp], up_view, down_view)
    assert decision.kind == PositionDecisionKind.TEMPORAL_ARB


def test_directional_opportunity_maps_to_directional():
    up_view = _view("BTC-UP-1", MarketSide.UP)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN)
    opp = Opportunity(
        "opp-1", "BTC-UP-1", OpportunityKind.DIRECTIONAL, edge=0.05, side=OrderSide.BUY, size=50.0,
        vwap_price=0.5, fees=0.01, slippage=0.0, safety_buffer=0.01,
    )
    decision = PositionEngine().decide(Asset.BTC, [opp], up_view, down_view)
    assert decision.kind == PositionDecisionKind.DIRECTIONAL


def test_rotation_when_time_short_and_opposing_opportunity_exists():
    held_position = Position("BTC-UP-1", size=20.0, avg_price=0.55)
    up_book = make_book("BTC-UP-1", bids=[(0.20, 100)], asks=[(0.22, 100)])
    up_view = _view("BTC-UP-1", MarketSide.UP, time_remaining_s=10.0, position=held_position, book=up_book)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN, time_remaining_s=10.0)

    opposing_opp = Opportunity(
        "opp-1", "BTC-DOWN-1", OpportunityKind.DIRECTIONAL, edge=0.10, side=OrderSide.BUY, size=20.0,
        vwap_price=0.75, fees=0.01, slippage=0.0, safety_buffer=0.01,
    )
    decision = PositionEngine(rotation_window_s=30.0).decide(Asset.BTC, [opposing_opp], up_view, down_view)
    assert decision.kind == PositionDecisionKind.ROTATION
    assert {leg.market_id for leg in decision.legs} == {"BTC-UP-1", "BTC-DOWN-1"}
    sell_leg = next(leg for leg in decision.legs if leg.side == OrderSide.SELL)
    assert sell_leg.market_id == "BTC-UP-1"
    assert sell_leg.size == 20.0
