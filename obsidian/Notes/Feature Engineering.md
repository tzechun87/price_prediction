---
tags: [notes]
---

# Feature Engineering

Used by: [[ETH Price Prediction (LSTM-GRU)]]

Features fed into [[LSTM]] / [[GRU]] (via `all_features` in the notebook):

- **Price/volume:** `Close`, `High`, `Low`, `Open`, `Volume`
- **Returns:** `Return_1d` (simple), `LogRet_1d` (log)
- **Momentum:** `RSI_14`, `StochRSI` (`ta.momentum`)
- **Trend:** `MACD`, `MACD_Signal`, `MACD_Hist` (`ta.trend.MACD`)
- **Volatility:** `BB_High`, `BB_Low`, `BB_Width` (Bollinger Bands)
- **Trend/cyclical:** `CCI_20`

All features are `StandardScaler`-normalized before windowing into
`lookback`-length sequences. Target is `Target_Close` (next-day close,
`horizon=1` by default).

Related: [[Gold-AAPL Signal Strategy (Untitled2)]] uses a smaller RSI/MACD
subset for its Random Forest features.
