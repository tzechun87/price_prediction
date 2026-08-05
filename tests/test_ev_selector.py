import pytest

from prob_engine.config import Settings
from prob_engine.models import Market, Outcome, Side, Venue
from prob_engine.selector.ev_selector import EVSelector


def make_market(venue: Venue, market_id: str, yes_price: float, no_price: float, fee: float = 0.0) -> Market:
    return Market(
        venue=venue,
        market_id=market_id,
        title=f"{market_id} test market",
        outcomes=[
            Outcome(outcome_id=f"{market_id}-yes", label="Yes", side=Side.YES, ask_price=yes_price),
            Outcome(outcome_id=f"{market_id}-no", label="No", side=Side.NO, ask_price=no_price),
        ],
        taker_fee_bps=fee,
    )


def test_score_market_computes_positive_edge_for_underpriced_yes():
    settings = Settings(min_edge=0.0)
    selector = EVSelector(settings)
    market = make_market(Venue.POLYMARKET, "m1", yes_price=0.40, no_price=0.62)

    opportunities = selector.score_market(market, fair_probability_yes=0.55)

    yes_opp = next(o for o in opportunities if o.outcome.side == Side.YES)
    assert yes_opp.edge == pytest.approx(0.15)
    assert yes_opp.expected_value > 0
    assert 0 <= yes_opp.kelly_fraction <= settings.max_kelly_fraction


def test_select_best_picks_highest_ev_across_venues():
    settings = Settings(min_edge=0.02)
    selector = EVSelector(settings)
    cheap_yes = make_market(Venue.KALSHI, "cheap", yes_price=0.30, no_price=0.72)
    expensive_yes = make_market(Venue.POLYMARKET, "expensive", yes_price=0.50, no_price=0.52)

    best = selector.select_best([cheap_yes, expensive_yes], fair_probability_yes=0.55)

    assert best is not None
    assert best.market_id == "cheap"
    assert best.outcome.side == Side.YES


def test_select_best_returns_none_when_no_edge_clears_threshold():
    settings = Settings(min_edge=0.10)
    selector = EVSelector(settings)
    fair_market = make_market(Venue.KALSHI, "fair", yes_price=0.55, no_price=0.47)

    assert selector.select_best([fair_market], fair_probability_yes=0.56) is None


def test_fees_reduce_expected_value():
    settings = Settings(min_edge=0.0)
    selector = EVSelector(settings)
    no_fee = make_market(Venue.KALSHI, "no-fee", yes_price=0.40, no_price=0.62, fee=0.0)
    with_fee = make_market(Venue.KALSHI, "fee", yes_price=0.40, no_price=0.62, fee=0.05)

    ev_no_fee = selector.score_market(no_fee, 0.55)[0].expected_value
    ev_with_fee = selector.score_market(with_fee, 0.55)[0].expected_value

    assert ev_with_fee < ev_no_fee
