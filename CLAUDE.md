# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repo combines an ETH price prediction notebook (LSTM/GRU models) with a Polymarket trading integration that uses model predictions to place bets on ETH price markets.

## Running the Paper Trade

The standalone paper trading script requires only `requests` (no ML stack):

```bash
pip install requests            # only dependency
python3 paper_trade.py          # auto-falls back to simulated data if APIs unreachable
python3 paper_trade.py --mock   # force simulated data
```

The full pipeline (requires trained model + all ML deps):

```bash
cp .env.example .env            # fill in POLYMARKET_PRIVATE_KEY
pip install -r requirements_polymarket.txt
python3 predict_and_trade.py    # DRY_RUN=true by default
DRY_RUN=false python3 predict_and_trade.py  # live trading
```

## Backtesting the Predictor

Walk-forward backtest of the EMA-trend predictor against historical ETH price data. Simulates daily Polymarket-style binary bets and reports win rate, ROI, Sharpe, and max drawdown. Requires only `yfinance pandas numpy`; auto-falls back to synthetic GBM data if yfinance is unreachable.

```bash
pip install yfinance pandas numpy
python3 backtest.py                              # live 1-year backtest
python3 backtest.py --mock                       # force synthetic data
python3 backtest.py --days 730 --threshold 0.005 # 2-year, only high-conviction bets
python3 backtest.py --odds 0.55 --csv trades.csv # unfavourable odds, save trade log
```

Key flags: `--days` (history window), `--stake` (max USDC per bet), `--odds` (token price, 0.50 = fair), `--threshold` (min momentum to bet), `--max-kelly` (position size cap).

## Training the Model

Open and run `ETH_Price_Prediction_LSTM_GRU.ipynb` in Jupyter or Google Colab (GPU recommended). The notebook saves trained models and scalers to `./artifacts/`:

```
artifacts/
  best_gru_model.keras   (or .h5)
  best_lstm_model.keras  (or .h5)
  feature_scaler.pkl
  target_scaler.pkl
```

These artefacts are required for `predict_and_trade.py`; without them it falls back to the EMA trend predictor.

## Architecture

### Prediction pipeline (`predict_and_trade.py`)

```
Config (env vars)
  -> ETHPredictor.predict()          # downloads ETH-USD via yfinance, engineers
  |                                  # 21 features, runs LSTM/GRU inference
  |                                  # (falls back to EMA trend if no model)
  -> PolymarketClient                # Gamma API (market data, no auth)
  -> MarketFinder.find_eth_price_markets()  # filters by strike +-30% of current price
  -> Trader.evaluate_markets()       # BUY_YES / BUY_NO / SKIP per market
  -> Trader.execute_decisions()      # places GTC limit orders via CLOB API
```

### `polymarket_integration/` package

| Module | Responsibility |
|--------|---------------|
| `config.py` | All settings via env vars; dummy key auto-injected in dry-run mode |
| `client.py` | Gamma REST (market search, prices) + CLOB (auth, order placement) |
| `markets.py` | `MarketFinder` -- keyword search, YES/NO token extraction, strike price parsing |
| `predictor.py` | `ETHPredictor` -- model loading, feature engineering, EMA fallback |
| `trader.py` | `Trader` -- directional logic, price filters, Kelly-inspired sizing |

### Key design decisions

- **Dry-run by default** (`DRY_RUN=true`): no orders are submitted unless explicitly overridden. The dummy private key (`0x000...001`) is used automatically so no wallet is needed for paper trading.
- **Gamma API for prices**: token midpoints are fetched from the public Gamma endpoint first (no auth), falling back to the CLOB endpoint only when authenticated.
- **EMA fallback predictor**: when `./artifacts/` is absent, `ETHPredictor` uses a dampened EMA-12/26 momentum signal instead of erroring out.
- **Strike-aware routing**: markets whose question contains "above/exceed/reach" map `BUY_YES` to bullish signals; "below/under" markets invert the logic.

## Environment Variables

See `.env.example` for the full list. Key ones:

| Variable | Default | Notes |
|----------|---------|-------|
| `POLYMARKET_PRIVATE_KEY` | *(dummy in dry-run)* | Polygon wallet key |
| `DRY_RUN` | `true` | Set `false` for live orders |
| `MAX_TRADE_USDC` | `10.0` | Max spend per trade |
| `MIN_MOVE_THRESHOLD` | `0.01` | Min predicted % move to act |
| `ARTIFACTS_DIR` | `./artifacts` | Trained model directory |

## Branch

Active development is on `claude/polymarket-integration-BFf4g`.
