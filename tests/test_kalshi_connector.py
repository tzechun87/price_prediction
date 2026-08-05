from prob_engine.config import Settings
from prob_engine.connectors.kalshi import KalshiConnector
from prob_engine.models import OrderRequest, Side, Venue
from tests.fakes import FakeResponse, FakeSession

KALSHI_MARKET = {
    "ticker": "ETH-4000-JUL26",
    "title": "Will ETH close above $4000?",
    "yes_ask": 45,
    "yes_bid": 43,
    "no_ask": 58,
    "no_bid": 55,
    "close_time": "2026-08-08T00:00:00Z",
}


def test_list_markets_parses_cents_to_probability():
    session = FakeSession(handler=lambda **_: FakeResponse({"markets": [KALSHI_MARKET]}))
    connector = KalshiConnector(settings=Settings(), session=session)

    markets = connector.list_markets(query="ETH")

    assert len(markets) == 1
    market = markets[0]
    assert market.venue == Venue.KALSHI
    assert market.market_id == "ETH-4000-JUL26"
    yes = market.outcome(Side.YES)
    assert yes.ask_price == 0.45
    assert yes.bid_price == 0.43
    assert session.calls[0]["params"]["ticker"] == "ETH"


def test_get_market_single_lookup():
    session = FakeSession(handler=lambda **_: FakeResponse({"market": KALSHI_MARKET}))
    connector = KalshiConnector(settings=Settings(), session=session)

    market = connector.get_market("ETH-4000-JUL26")

    assert market.market_id == "ETH-4000-JUL26"


def test_place_order_dry_run_never_touches_network():
    session = FakeSession(handler=lambda **_: FakeResponse({}))
    connector = KalshiConnector(settings=Settings(), session=session)
    order = OrderRequest(
        venue=Venue.KALSHI,
        market_id="ETH-4000-JUL26",
        outcome_id="ETH-4000-JUL26:yes",
        side=Side.YES,
        limit_price=0.45,
        size_usd=10.0,
    )

    result = connector.place_order(order, dry_run=True)

    assert result.dry_run is True
    assert session.calls == []


def test_place_order_live_without_credentials_raises():
    session = FakeSession(handler=lambda **_: FakeResponse({}))
    connector = KalshiConnector(settings=Settings(), session=session)
    order = OrderRequest(
        venue=Venue.KALSHI,
        market_id="ETH-4000-JUL26",
        outcome_id="ETH-4000-JUL26:yes",
        side=Side.YES,
        limit_price=0.45,
        size_usd=10.0,
    )

    try:
        connector.place_order(order, dry_run=False)
        assert False, "expected ConnectorError"
    except Exception as exc:
        assert "KALSHI_API_KEY_ID" in str(exc)


def test_signing_produces_expected_headers():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".pem") as f:
        f.write(pem)
        f.flush()
        settings = Settings(kalshi_api_key_id="key-123", kalshi_private_key_path=f.name)
        connector = KalshiConnector(settings=settings, session=FakeSession(handler=lambda **_: FakeResponse({})))

        headers = connector._sign("GET", "/trade-api/v2/portfolio/orders")

        assert headers["KALSHI-ACCESS-KEY"] == "key-123"
        assert "KALSHI-ACCESS-TIMESTAMP" in headers
        assert len(headers["KALSHI-ACCESS-SIGNATURE"]) > 0
