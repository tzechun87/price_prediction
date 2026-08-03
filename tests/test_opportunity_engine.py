import dataclasses

from tests.factories import NOW, make_book, make_market
from trading_system.config import DEFAULT_CONFIG
from trading_system.models import Asset, FairValue, FeatureVector, MarketSide, Position
from trading_system.opportunity_engine.opportunities import OpportunityEngine
from trading_system.state_engine.state import MarketView


def _view(market_id, side, book) -> MarketView:
    market = make_market(asset=Asset.BTC, side=side, market_id=market_id, paired_market_id="other")
    return MarketView(
        market=market,
        paired_market=None,
        order_book=book,
        paired_order_book=None,
        price_history=(),
        trade_history=(),
        position=Position(market_id),
        time_remaining_s=600.0,
    )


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
        time_remaining_s=600.0,
        spot_price=65_000.0,
        strike_price=65_000.0,
    )
    base.update(overrides)
    return FeatureVector(**base)


def _engine() -> OpportunityEngine:
    return OpportunityEngine(DEFAULT_CONFIG.opportunity, DEFAULT_CONFIG.fees)


def test_directional_opportunity_found_when_underpriced():
    book = make_book("BTC-UP-1", bids=[(0.30, 100)], asks=[(0.32, 100)])
    view = _view("BTC-UP-1", MarketSide.UP, book)
    fair_value = FairValue("BTC-UP-1", NOW, p_up=0.60, p_down=0.40, uncertainty=0.1)

    opp = _engine().find_directional(view, fair_value, _features())
    assert opp is not None
    assert opp.edge > 0
    assert opp.fair_probability == 0.60


def test_no_directional_opportunity_when_fairly_priced():
    book = make_book("BTC-UP-1", bids=[(0.59, 100)], asks=[(0.61, 100)])
    view = _view("BTC-UP-1", MarketSide.UP, book)
    fair_value = FairValue("BTC-UP-1", NOW, p_up=0.60, p_down=0.40, uncertainty=0.1)

    assert _engine().find_directional(view, fair_value, _features()) is None


def test_pair_arbitrage_found_when_legs_cross_below_one():
    up_book = make_book("BTC-UP-1", bids=[(0.44, 100)], asks=[(0.46, 100)])
    down_book = make_book("BTC-DOWN-1", bids=[(0.44, 100)], asks=[(0.46, 100)])
    up_view = _view("BTC-UP-1", MarketSide.UP, up_book)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN, down_book)

    opp = _engine().find_pair_arbitrage(up_view, down_view)
    assert opp is not None
    assert opp.edge > 0
    assert len(opp.legs) == 2


def test_pair_arbitrage_absent_when_legs_sum_above_one():
    up_book = make_book("BTC-UP-1", bids=[(0.49, 100)], asks=[(0.52, 100)])
    down_book = make_book("BTC-DOWN-1", bids=[(0.49, 100)], asks=[(0.52, 100)])
    up_view = _view("BTC-UP-1", MarketSide.UP, up_book)
    down_view = _view("BTC-DOWN-1", MarketSide.DOWN, down_book)

    assert _engine().find_pair_arbitrage(up_view, down_view) is None


def test_cross_market_anomaly_requires_matching_side_and_threshold():
    book = make_book("BTC-UP-1", bids=[(0.49, 100)], asks=[(0.51, 100)])
    up_view = _view("BTC-UP-1", MarketSide.UP, book)
    fair_value = FairValue("BTC-UP-1", NOW, p_up=0.60, p_down=0.40, uncertainty=0.1)
    strong_features = _features(
        cross_market_spread=0.02,  # BTC outperforming peers -> favors UP
        cross_market_zscore=2.0,  # unusual relative to the spread's own history
    )
    opp = _engine().find_cross_market_anomaly(up_view, fair_value, strong_features)
    assert opp is not None

    weak_features = dataclasses.replace(strong_features, cross_market_zscore=0.1)
    assert _engine().find_cross_market_anomaly(up_view, fair_value, weak_features) is None

    down_view = _view("BTC-DOWN-1", MarketSide.DOWN, book)
    assert _engine().find_cross_market_anomaly(down_view, fair_value, strong_features) is None
