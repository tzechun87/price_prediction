from datetime import timedelta

from tests.factories import NOW, make_book, make_market
from trading_system.config import DEFAULT_CONFIG
from trading_system.models import Asset, Fill, MarketSide, MarketStatus, OrderSide, PriceTick
from trading_system.state_engine.state import StateEngine


def test_price_tick_and_order_book_feed_market_view():
    state = StateEngine(DEFAULT_CONFIG)
    up = make_market(market_id="BTC-UP-1", paired_market_id="BTC-DOWN-1")
    down = make_market(side=MarketSide.DOWN, market_id="BTC-DOWN-1", paired_market_id="BTC-UP-1")
    state.on_market_event(up)
    state.on_market_event(down)
    state.on_order_book(make_book("BTC-UP-1", [(0.48, 10)], [(0.52, 10)]))

    view = state.get_market_view("BTC-UP-1")
    assert view is not None
    assert view.market.market_id == "BTC-UP-1"
    assert view.paired_market.market_id == "BTC-DOWN-1"
    assert view.order_book is not None
    assert view.order_book.best_ask.price == 0.52


def test_active_market_views_excludes_resolved():
    state = StateEngine(DEFAULT_CONFIG)
    up = make_market(market_id="BTC-UP-1", paired_market_id="BTC-DOWN-1")
    down = make_market(side=MarketSide.DOWN, market_id="BTC-DOWN-1", paired_market_id="BTC-UP-1")
    state.on_market_event(up)
    state.on_market_event(down)
    assert len(state.active_market_views()) == 2

    resolved = make_market(market_id="BTC-UP-1", paired_market_id="BTC-DOWN-1")
    resolved.status = MarketStatus.RESOLVED
    state.on_market_event(resolved)
    remaining = state.active_market_views()
    assert len(remaining) == 1
    assert remaining[0].market.market_id == "BTC-DOWN-1"


def test_record_fill_updates_position_and_collateral():
    state = StateEngine(DEFAULT_CONFIG)
    starting = state.available_collateral
    fill = Fill("f1", "o1", "BTC-UP-1", OrderSide.BUY, price=0.55, size=10.0, fee=0.05, timestamp=NOW)
    state.record_fill(fill)

    position = state.positions["BTC-UP-1"]
    assert position.size == 10.0
    assert position.avg_price == 0.55
    assert state.available_collateral == starting - (0.55 * 10.0 + 0.05)


def test_market_resolution_settles_winning_position():
    state = StateEngine(DEFAULT_CONFIG)
    up = make_market(asset=Asset.BTC, market_id="BTC-UP-1", opening_price=100.0, paired_market_id="BTC-DOWN-1")
    state.on_market_event(up)
    state.on_price_tick(PriceTick(Asset.BTC, 110.0, NOW))  # price went up
    fill = Fill("f1", "o1", "BTC-UP-1", OrderSide.BUY, price=0.6, size=10.0, fee=0.0, timestamp=NOW)
    state.record_fill(fill)
    collateral_after_buy = state.available_collateral

    resolved = make_market(market_id="BTC-UP-1", opening_price=100.0, paired_market_id="BTC-DOWN-1")
    resolved.status = MarketStatus.RESOLVED
    state.on_market_event(resolved)

    assert state.positions["BTC-UP-1"].size == 0.0
    assert state.realized_pnl > 0  # bought UP shares at 0.6, asset went up -> pays out 1.0/share
    assert state.available_collateral == collateral_after_buy + 10.0 * 1.0
