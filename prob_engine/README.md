# AI Probability Engine

```
World.xyz   Polymarket   Kalshi
     \          |          /
      \         |         /
         Best EV Selector
               |
       Execution Engine
```

Pulls the same binary event's quotes from three prediction-market venues,
scores every outcome against a fair-probability estimate you supply, and
routes the highest-expected-value opportunity to an execution engine.

## Install

```bash
pip install -r prob_engine/requirements.txt
```

Polymarket order placement additionally needs `py_clob_client_v2`
(`pip install py_clob_client_v2`) — only if you plan to trade live there.
Reads (market discovery, quotes) never need it.

## Safety model

**Everything defaults to paper trading.** No connector will place a real
order, and no funds can move, unless *both* of the following are true:

1. `PROB_ENGINE_DRY_RUN=false` is set in the environment, **and**
2. the caller explicitly passes `confirm_live=True` to
   `ExecutionEngine.execute()` (the CLI's `--live` flag does this).

Either alone is not enough — this is intentional, so live trading never
happens by accident. See `execution/engine.py`.

## Configuration (environment variables)

| Variable | Purpose |
|---|---|
| `POLYMARKET_PRIVATE_KEY` | Wallet private key, only needed for live Polymarket orders |
| `POLYMARKET_CHAIN_ID` | Defaults to `137` (Polygon mainnet) |
| `KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH` | Kalshi API key pair, only needed for live orders |
| `WORLDXYZ_API_KEY`, `WORLDXYZ_BASE_URL` | World.xyz credentials — see note below |
| `PROB_ENGINE_MIN_EDGE` | Minimum `fair_probability - price` edge to act on (default `0.03`) |
| `PROB_ENGINE_MAX_KELLY_FRACTION` | Cap on the Kelly-sized position, as a fraction of bankroll (default `0.25`) |
| `PROB_ENGINE_MAX_POSITION_USD` | Hard dollar cap per trade (default `100`) |
| `PROB_ENGINE_DRY_RUN` | Set to `false` to allow live trading (default `true`) |

Reads (market listing, quotes) for Polymarket and Kalshi use their public,
unauthenticated REST APIs and work without any of the above.

### World.xyz note

World.xyz has no publicly published REST API reference as of this writing.
`connectors/worldxyz.py` targets a conventional REST shape consistent with
the other two connectors, clearly marked as best-effort in that module's
docstring. Confirm real endpoint paths and response shapes against World.xyz
before relying on it for live trading, and update `_parse_market` to match.

## Usage

```bash
python -m prob_engine.cli --query "ETH above $4000" --fair-prob 0.55 --bankroll 500
```

Prints the resulting paper-trade fill. Add `--live` (with
`PROB_ENGINE_DRY_RUN=false` set) to place a real order once you've supplied
the venue credentials above.

## Layout

- `models.py` — shared types (`Market`, `Outcome`, `EVOpportunity`, `OrderRequest`/`OrderResult`)
- `connectors/` — one client per venue, all implementing `MarketConnector`
- `selector/ev_selector.py` — the Best EV Selector: scores outcomes, applies
  a minimum-edge cutoff, sizes with fractional Kelly
- `execution/engine.py` — the Execution Engine: position sizing, risk caps,
  paper-trading ledger, the live-trading double gate
- `orchestrator.py` — wires the above into `ProbabilityEngine`
- `cli.py` — command-line entry point

## Tests

```bash
python -m pytest tests/
```

All connector tests use an injected fake HTTP session — no real network
calls or live orders happen when running the suite.
