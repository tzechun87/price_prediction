import pytest

from prob_engine.config import Settings
from prob_engine.connectors.base import MarketConnector
from prob_engine.execution.engine import ExecutionEngine, ExecutionError
from prob_engine.models import EVOpportunity, Outcome, OrderRequest, OrderResult, Side, Venue


class FakeConnector(MarketConnector):
    venue_name = "fake"

    def __init__(self):
        self.placed: list[tuple[OrderRequest, bool]] = []

    def list_markets(self, query=None, limit=50):
        return []

    def get_market(self, market_id):
        raise NotImplementedError

    def place_order(self, order: OrderRequest, dry_run: bool = True) -> OrderResult:
        self.placed.append((order, dry_run))
        return OrderResult(
            request=order,
            dry_run=dry_run,
            accepted=True,
            venue_order_id="fake-1" if not dry_run else None,
            filled_size_usd=order.size_usd,
            avg_price=order.limit_price,
            message="ok",
        )


def make_opportunity(kelly_fraction=0.1, edge=0.1, venue=Venue.KALSHI) -> EVOpportunity:
    outcome = Outcome(outcome_id="m1-yes", label="Yes", side=Side.YES, ask_price=0.4)
    return EVOpportunity(
        venue=venue,
        market_id="m1",
        market_title="test market",
        outcome=outcome,
        fair_probability=0.5,
        entry_price=0.4,
        edge=edge,
        expected_value=0.2,
        kelly_fraction=kelly_fraction,
    )


def test_size_position_respects_max_position_cap():
    settings = Settings(max_position_usd=20.0)
    connector = FakeConnector()
    engine = ExecutionEngine(settings=settings, connectors={Venue.KALSHI: connector}, bankroll_usd=1000.0)
    opportunity = make_opportunity(kelly_fraction=0.5)  # 0.5 * 1000 = 500, capped to 20

    assert engine.size_position(opportunity) == 20.0


def test_execute_defaults_to_dry_run():
    settings = Settings(dry_run=True)
    connector = FakeConnector()
    engine = ExecutionEngine(settings=settings, connectors={Venue.KALSHI: connector}, bankroll_usd=100.0)
    opportunity = make_opportunity(kelly_fraction=0.1)

    result = engine.execute(opportunity)

    assert result.dry_run is True
    assert connector.placed[0][1] is True
    assert len(engine.ledger) == 1


def test_execute_refuses_live_without_confirm_even_if_dry_run_is_false():
    settings = Settings(dry_run=False)
    connector = FakeConnector()
    engine = ExecutionEngine(settings=settings, connectors={Venue.KALSHI: connector}, bankroll_usd=100.0)
    opportunity = make_opportunity(kelly_fraction=0.1)

    with pytest.raises(ExecutionError):
        engine.execute(opportunity, confirm_live=False)

    assert connector.placed == []  # no order was ever sent to the connector


def test_execute_live_requires_both_dry_run_false_and_confirm_live():
    settings = Settings(dry_run=False)
    connector = FakeConnector()
    engine = ExecutionEngine(settings=settings, connectors={Venue.KALSHI: connector}, bankroll_usd=100.0)
    opportunity = make_opportunity(kelly_fraction=0.1)

    result = engine.execute(opportunity, confirm_live=True)

    assert result.dry_run is False
    assert connector.placed[0][1] is False


def test_execute_raises_when_sized_position_is_zero():
    settings = Settings()
    connector = FakeConnector()
    engine = ExecutionEngine(settings=settings, connectors={Venue.KALSHI: connector}, bankroll_usd=100.0)
    opportunity = make_opportunity(kelly_fraction=0.0)

    with pytest.raises(ExecutionError):
        engine.execute(opportunity)


def test_execute_raises_for_missing_connector():
    settings = Settings()
    engine = ExecutionEngine(settings=settings, connectors={}, bankroll_usd=100.0)
    opportunity = make_opportunity(kelly_fraction=0.1, venue=Venue.WORLDXYZ)

    with pytest.raises(ExecutionError):
        engine.execute(opportunity)
