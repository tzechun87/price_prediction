---
tags: [notes]
---

# Trading Strategy

## ETH threshold strategy (used in [[ETH Price Prediction (LSTM-GRU)]])

Simple threshold on predicted-vs-actual percentage difference:

- **Buy** if `(pred - actual) / actual >= +1%`
- **Sell** if `(pred - actual) / actual <= -1%`
- **Hold** otherwise

Applied post-hoc to the test-set predictions of whichever model ([[LSTM]] or
[[GRU]]) had the lower RMSE. Not yet backtested for cumulative
return/drawdown — the notebook's evaluation cells for this are still being
debugged (see known issues in that project note).

## Gold/AAPL classifier strategy (used in [[Gold-AAPL Signal Strategy (Untitled2)]])

Direct classification instead of a threshold: [[Random Forest Classifier]]
predicts next-day direction; `Buy` if predicted up, `Hold/Sell` otherwise.
Portfolio value and cumulative returns are tracked, but a Monte Carlo
robustness check is still unimplemented.

## Ideas to compare later

- [ ] Backtest ETH threshold strategy with realistic transaction costs
- [ ] Compare threshold-based vs. classifier-based signal design head-to-head on the same asset
- [ ] Add walk-forward (rolling retrain) evaluation instead of a single train/test split
