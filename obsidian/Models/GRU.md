---
tags: [model]
---

# GRU

Used in: [[ETH Price Prediction (LSTM-GRU)]]

Mirror architecture of [[LSTM]] with `GRU` layers in place of `LSTM` layers
(same unit sizes, dropout, dense head). In the notebook's last run, GRU had
the lower test RMSE and was selected as the model used downstream for the
buy/sell signal strategy — see [[Trading Strategy]].
