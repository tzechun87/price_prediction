import json

from prob_engine.config import Settings
from prob_engine.connectors.polymarket import PolymarketConnector
from prob_engine.models import OrderRequest, Side, Venue
from tests.fakes import FakeResponse, FakeSession

GAMMA_MARKET = {
    "id": "123",
    "conditionId": "0xabc",
    "question": "Will ETH close above $4000 on Friday?",
    "clobTokenIds": json.dumps(["tok-yes", "tok-no"]),
    "outcomePrices": json.dumps(["0.42", "0.58"]),
    "outcomes": json.dumps(["Yes", "No"]),
    "endDate": "2026-08-08T00:00:00Z",
}


def make_connector(payload):
    session = FakeSession(handler=lambda **_: FakeResponse(payload))
    return PolymarketConnector(settings=Settings(), session=session), session


def test_list_markets_parses_binary_market():
    connector, session = make_connector([GAMMA_MARKET])

    markets = connector.list_markets(query="ETH")

    assert len(markets) == 1
    market = markets[0]
    assert market.venue == Venue.POLYMARKET
    assert market.market_id == "0xabc"
    assert {o.side for o in market.outcomes} == {Side.YES, Side.NO}
    yes = market.outcome(Side.YES)
    assert yes.ask_price == 0.42
    assert session.calls[0]["params"]["search"] == "ETH"


def test_list_markets_skips_non_binary_markets():
    non_binary = dict(GAMMA_MARKET, clobTokenIds=json.dumps(["a", "b", "c"]))
    connector, _ = make_connector([non_binary])

    assert connector.list_markets() == []


def test_place_order_dry_run_never_touches_network():
    connector, session = make_connector([])
    order = OrderRequest(
        venue=Venue.POLYMARKET,
        market_id="0xabc",
        outcome_id="tok-yes",
        side=Side.YES,
        limit_price=0.42,
        size_usd=10.0,
    )

    result = connector.place_order(order, dry_run=True)

    assert result.dry_run is True
    assert result.accepted is True
    assert session.calls == []  # no HTTP call was made for the dry-run order
