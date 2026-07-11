---
tags: [model]
---

# LSTM

Used in: [[ETH Price Prediction (LSTM-GRU)]]

`Sequential`: `LSTM(96, return_sequences=True) → Dropout(0.2) → LSTM(48) →
Dropout(0.2) → Dense(64, relu) → Dense(1)`. Optimizer `Adam`, loss `MSE`
(inferred from `compile` call), learning rate 0.001.

Compared against [[GRU]] on the same feature set; see [[Experiment Log]] for
head-to-head RMSE/MAE/MAPE once a clean run is logged.
