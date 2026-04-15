# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Jupyter/Colab-based ETH-USD price prediction using LSTM and GRU deep learning models. The project trains both architectures on historical OHLCV + technical indicator data, compares their accuracy, and generates trading signals from predictions.

## Running the Project

This is a notebook-first project with no build system or test runner. All execution is cell-by-cell.

**Install dependencies** (run in notebook or terminal):
```bash
pip install yfinance pandas torch scikit-learn matplotlib ta tensorflow
```

**Local Jupyter**:
```bash
jupyter notebook ETH_Price_Prediction_LSTM_GRU.ipynb
```

**Google Colab** (recommended — GPU optional but faster):
Open `ETH_Price_Prediction_LSTM_GRU.ipynb` in Colab, then run cells sequentially. Enable GPU via Runtime → Change runtime type → GPU.

## Notebook Architecture

### `ETH_Price_Prediction_LSTM_GRU.ipynb` — Main pipeline

| Cell | Purpose |
|------|---------|
| 6 | **Config** — all tunable parameters live here |
| 7 | Data download via `yfinance` (ETH-USD daily OHLCV) |
| 8 | Feature engineering — 16 technical indicators (RSI, MACD, Bollinger Bands, etc.) + target (next-day Close shifted by `horizon`) |
| 9 | Train/val/test split (70/15/15), StandardScaler, sequence builder → shape `(N, lookback, 16)` |
| 10 | Model definitions: `make_lstm()` and `make_gru()` — identical structure, swap layer type |
| 11 | Training with EarlyStopping (patience=10) + ModelCheckpoint → `checkpoints/` |
| 12 | Evaluation: MAE, RMSE, MAPE; inverse-scales predictions back to USD |
| 14 | Saves best model and scalers via joblib |
| 17–46 | Trading signal generation (iterative debugging — many cells are refinements of earlier attempts) |

### `Untitled2.ipynb` — Monte Carlo simulation
Runs Geometric Brownian Motion across 1000+ price paths to evaluate trading strategy risk/return distributions.

## Key Configuration (Cell 6)

```python
symbol       = 'ETH-USD'
lookback     = 60      # sequence window in days
horizon      = 1       # prediction horizon (1 = next-day close)
test_size_ratio  = 0.15
val_size_ratio   = 0.15
batch_size   = 128
epochs       = 50
learning_rate = 0.001
lstm_units   = 96
gru_units    = 96
dropout_rate = 0.2
seed         = 42
```

## Model Architecture

Both LSTM and GRU models follow the same template:
```
Input(60, 16) → RNN(96) → Dropout(0.2) → RNN(48) → Dropout(0.2) → Dense(64, relu) → Dense(1)
```
Loss: MSE, Optimizer: Adam. Best weights saved to `checkpoints/lstm_best.keras` / `checkpoints/gru_best.keras`.

## Related Tools

`~/tradingview-mcp-jackson` — TradingView MCP server (68 tools for live chart control via CDP). Configured in `~/.claude/.mcp.json`. Requires TradingView Desktop running with `--remote-debugging-port=9222`. Use `tv_health_check` to verify connection.

## Codebase Conventions

- **Inverse scaling is required** before comparing predictions to prices — always call `scaler_y.inverse_transform()` on model outputs.
- Scalers (`scaler_X`, `scaler_y`) are fit on training data only and must be reloaded (via joblib) for inference outside the notebook.
- Cells 17–46 in the main notebook are iterative — earlier signal-generation cells were superseded by later ones. The last working version is the authoritative implementation.
- `#@title` decorators are Colab-specific UI markers, not functional code.
