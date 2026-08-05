from prob_engine.config import Settings
from prob_engine.connectors.worldxyz import WorldXyzConnector
from prob_engine.models import OrderRequest, Side, Venue
from tests.fakes import FakeResponse, FakeSession

WORLDXYZ_MARKET = {
    "id": "wx-1",
    "title": "Will ETH close above $4000?",
    "outcomes": [
        {"id": "wx-1-yes", "label": "Yes", "ask_price": 0.47, "bid_price": 0.45},
        {"id": "wx-1-no", "label": "No", "ask_price": 0.55, "bid_price": 0.53},
    ],
}


def test_list_markets_parses_outcomes():
    session = FakeSession(handler=lambda **_: FakeResponse({"markets": [WORLDXYZ_MARKET]}))
    connector = WorldXyzConnector(settings=Settings(), session=session)

    markets = connector.list_markets(query="ETH")

    assert len(markets) == 1
    market = markets[0]
    assert market.venue == Venue.WORLDXYZ
    yes = market.outcome(Side.YES)
    assert yes.ask_price == 0.47


def test_place_order_dry_run_never_touches_network():
    session = FakeSession(handler=lambda **_: FakeResponse({}))
    connector = WorldXyzConnector(settings=Settings(), session=session)
    order = OrderRequest(
        venue=Venue.WORLDXYZ,
        market_id="wx-1",
        outcome_id="wx-1-yes",
        side=Side.YES,
        limit_price=0.47,
        size_usd=10.0,
    )

    result = connector.place_order(order, dry_run=True)

    assert result.dry_run is True
    assert session.calls == []


def test_place_order_live_without_api_key_raises():
    session = FakeSession(handler=lambda **_: FakeResponse({}))
    connector = WorldXyzConnector(settings=Settings(), session=session)
    order = OrderRequest(
        venue=Venue.WORLDXYZ,
        market_id="wx-1",
        outcome_id="wx-1-yes",
        side=Side.YES,
        limit_price=0.47,
        size_usd=10.0,
    )

    try:
        connector.place_order(order, dry_run=False)
        assert False, "expected ConnectorError"
    except Exception as exc:
        assert "WORLDXYZ_API_KEY" in str(exc)
