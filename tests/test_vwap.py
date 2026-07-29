from trading_system.models import OrderBookLevel
from trading_system.opportunity_engine.opportunities import simulate_vwap_fill


def test_fills_within_single_level():
    levels = [OrderBookLevel(0.50, 100.0), OrderBookLevel(0.51, 100.0)]
    vwap, filled = simulate_vwap_fill(levels, 40.0)
    assert filled == 40.0
    assert vwap == 0.50


def test_walks_multiple_levels():
    levels = [OrderBookLevel(0.50, 10.0), OrderBookLevel(0.52, 10.0), OrderBookLevel(0.54, 10.0)]
    vwap, filled = simulate_vwap_fill(levels, 25.0)
    assert filled == 25.0
    expected_cost = 10 * 0.50 + 10 * 0.52 + 5 * 0.54
    assert vwap == expected_cost / 25.0


def test_partial_fill_when_book_thin():
    levels = [OrderBookLevel(0.50, 5.0), OrderBookLevel(0.52, 5.0)]
    vwap, filled = simulate_vwap_fill(levels, 50.0)
    assert filled == 10.0
    assert vwap == (5 * 0.50 + 5 * 0.52) / 10.0


def test_empty_book_returns_no_fill():
    vwap, filled = simulate_vwap_fill([], 10.0)
    assert filled == 0.0
    assert vwap == 0.0
