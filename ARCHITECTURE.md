# Trading System Architecture

`trading_system/` is a scaffold for a crypto prediction-market (Polymarket-style)
trading system, built around short-dated UP/DOWN markets on BTC/ETH/SOL.
Each layer of the pipeline below is a real, working implementation wired to
a simulated data source (`MockDataSource`) — there are no live exchange
credentials or order placement against a real venue. Swap the data source
and the Execution Engine's fill simulation for real clients to go live;
every other layer is written against interfaces that don't change.

```
External Data Sources (BTC/ETH/SOL prices, resolution feed, Polymarket CLOB)
        -> Data Gateway        (trading_system/data_gateway)
        -> State Engine        (trading_system/state_engine)
        -> Feature Engine      (trading_system/feature_engine)
        -> Pricing Engine      (trading_system/pricing_engine)
        -> Opportunity Engine  (trading_system/opportunity_engine)
        -> Position Engine     (trading_system/position_engine)
        -> Risk Engine         (trading_system/risk_engine)
        -> Execution Engine    (trading_system/execution_engine)
        -> Persistence & Monitoring (trading_system/persistence)
```

`trading_system/orchestrator.py` wires all of the above into a single
runnable pipeline; `trading_system/main.py` is the CLI entrypoint.

## Layer by layer

**Data Gateway** (`data_gateway/`) — `DataSource` is the interface real
WebSocket/REST clients implement; `MockDataSource` is the simulated
stand-in (synthetic BTC/ETH/SOL price streams + a Polymarket-style UP/DOWN
order book that reprices off those streams). `DataGateway` wraps any
`DataSource` with reconnection/backoff, timestamp validation and
out-of-order rejection, deduplication, and stale-data detection.

**State Engine** (`state_engine/state.py`) — the single source of truth:
markets, order books, positions, orders, fills, opening prices, resolution
times, available collateral. Every other engine reads a `MarketView`
(market + paired market + books + recent history + position) from here
rather than holding its own copy. Handles market resolution settlement
(pays out positions based on whether the asset finished above/below its
opening price).

**Feature Engine** (`feature_engine/features.py`) — turns state into
signals: momentum, volatility, distance from open, order-book imbalance,
trade flow, cross-market spread (this asset's momentum vs. its peers'), and
time remaining to resolution. The spread also gets a rolling z-score
(`cross_market_zscore`, via `cross_market_zscore()`) — "unusual" is judged
against the spread's own historical mean/stdev rather than a fixed cutoff,
since a 1% spread means something different in a calm market than a choppy
one.

**Pricing Engine** (`pricing_engine/pricing.py`) — a sequential Bayesian
updater (`bayesian_update()`): each tick's posterior becomes the next
tick's prior. Features are folded in as two evidence clusters rather than
five independent updates, because several of them are reactions to the same
underlying event — a BTC move shows up in distance-from-open, momentum,
*and* the cross-market spread all at once, and treating that as three
independent confirmations would manufacture false confidence. Each
cluster's combined z-score is discounted (`PricingConfig.price_signal_discount`
/ `orderflow_signal_discount`) before being converted to a likelihood ratio.
The result is blended with a "price can't reverse" pull as resolution
approaches, and the stale prior decays back toward 0.5 each tick. Keeps a
rolling fair-value history per market. This is the seam to swap in a
trained model later — nothing downstream depends on how `FairValue` was
produced.

**Opportunity Engine** (`opportunity_engine/opportunities.py`) — turns fair
value + order book into fee/slippage-adjusted opportunities, all routed
through the same VWAP fill simulation:
- *directional*: fair value vs. actual cost to fill against the book
- *pair arbitrage*: UP ask + DOWN ask summing to meaningfully less than $1
- *cross-market anomaly*: the spread's z-score exceeds
  `min_cross_market_zscore`, corroborating a directional edge that's real
  but below the standalone directional bar (`cross_market_edge_discount`)

Each directional/anomaly opportunity carries `fair_probability`, the
model's P(this side wins) — the input Kelly sizing needs downstream.

**Position Engine** (`position_engine/positions.py`) — turns opportunities
+ current holdings into one `PositionDecision`: `DIRECTIONAL`, `HEDGED`
(pair arb), `TEMPORAL_ARB` (cross-market lag), `ROTATION` (exit a held
position into resolution when the market has moved against it), or
`NO_TRADE`. Propagates `fair_probability` onto each `OrderLeg` as
`win_probability` (`None` for exit/hedge legs, which aren't Kelly- or
reservation-gated).

**Risk Engine** (`risk_engine/risk.py`) — the last gate before execution:
per-market and per-asset exposure limits, a rough cross-asset correlation
cap, an open-markets inventory limit, a drawdown-triggered kill switch, a
data-health check against the gateway, and a fractional-Kelly cap
(`fractional_kelly_size()`) on any leg that carries a `win_probability` —
scaled by `RiskConfig.kelly_fraction` (default 0.25 of full Kelly) to
reduce sensitivity to any single probability estimate being wrong.
Approves, rejects, or scales down a decision's size — never changes its
kind.

**Execution Engine** (`execution_engine/execution.py`) — maker/taker
selection, order slicing above a configurable child-order size,
cancel/replace for maker orders that don't fully fill at top-of-book,
partial-fill handling, second-leg recovery (unwinding an over-filled leg of
a hedge when its counterpart couldn't keep up), an inventory-adjusted
reservation price, and an order/fill ledger reconciliation check. The
reservation price (`reservation = fair_value - position_size *
risk_aversion * volatility² * time_remaining_fraction`) caps which book
levels a leg is willing to take against: a large existing position lowers
the ceiling it'll pay to add more of that side (and lowers the floor it'll
accept to sell it down), computed once per leg and held fixed through
cancel/replace so a taker replacement can't chase straight through the
limit it was meant to enforce. Fills are simulated by walking the same
order-book snapshot the Opportunity Engine used to evaluate the trade.

**Persistence & Monitoring** (`persistence/store.py`) — append-only JSONL
logs for events, decisions (+ the opportunities and risk decision behind
each one), orders, fills, PnL snapshots, and alerts, plus a `replay()`
generator to reconstruct a run after the fact.

## Running it

```
python -m trading_system.main --ticks 300 --seed 7 --data-dir ./run_data
python -m pytest tests/
```

No network access or credentials are required — everything runs against
`MockDataSource`.

## Known scaffold-level simplifications

- Pricing is a hand-tuned Bayesian updater with fixed weights/discounts, not
  a trained or calibrated model.
- Maker fills assume top-of-book queue priority (no partial-queue modeling).
- The mock order book always carries a spread, so pair-arbitrage in a
  default run is rare by construction; `tests/test_opportunity_engine.py`
  exercises it directly with a crossed synthetic book.
- The reservation price is recomputed once per leg (from inventory/vol at
  the start of that decision cycle), not continuously as fills land within
  the leg.
- Reconciliation compares the local order ledger to the local fill ledger;
  against a real exchange this is where local state gets diffed against
  exchange-reported balances and open orders.
