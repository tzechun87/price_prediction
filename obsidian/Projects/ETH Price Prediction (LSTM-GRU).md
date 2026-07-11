---
tags: [project, eth]
---

# ETH Price Prediction (LSTM & GRU)

Source: `ETH_Price_Prediction_LSTM_GRU.ipynb` · Home: [[Dashboard]]

Downloads ETH-USD daily history via `yfinance`, engineers technical
indicators, trains an [[LSTM]] and a [[GRU]] to forecast next-day close, then
layers a simple threshold-based buy/sell signal on top of the predictions.

## Config (defaults in the notebook)

| Param | Value |
|---|---|
| Symbol | `ETH-USD` |
| Start date | `2017-01-01` |
| Lookback window | 60 days |
| Horizon | 1 (next-day close) |
| Test / Val split | 15% / 15% |
| Batch size | 128 |
| Epochs | 50 (with `EarlyStopping`, patience 10) |
| Learning rate | 0.001 |
| LSTM units | 96 |

## Pipeline

1. **Download & clean** — daily OHLCV via `yfinance`.
2. **Feature engineering** — see [[Feature Engineering]] (RSI, StochRSI, MACD, Bollinger Bands, CCI, returns).
3. **Split & scale** — chronological train/val/test split, `StandardScaler`.
4. **Train** — [[LSTM]] and [[GRU]] in parallel, checkpointed to `checkpoints/`.
5. **Evaluate** — RMSE / MAE / MAPE on the test set; best model picked by lowest RMSE (GRU wins in the notebook's last run).
6. **Save artifacts** — scalers + final models to `artifacts/`.
7. **Signal strategy** — see [[Trading Strategy]]; ±1% threshold on predicted vs. actual price.
8. **Visualize** — actual vs. predicted price with buy/sell markers.

## Known issues

- The signal-generation section was built interactively (Colab "Task" cells)
  and has leftover retry cells — `rmse_g`/`rmse_l` referenced before being
  defined, model objects (`gru`/`lstm`) going out of scope and needing a
  reload from `artifacts/`. Needs a cleanup pass so it runs top-to-bottom
  without the try/except reload dance.
- No fixed random seed noted for train/val/test split or model init, so runs
  aren't reproducible run-to-run.

## Results

Not yet logged — see [[Experiment Log]]. Fill in RMSE/MAE/MAPE per model
after a clean run.

## Next steps (from the notebook's own notes)

- Multi-step forecasting (`horizon > 1`)
- Sweep lookback window / feature set
- LR schedulers, deeper models
- Exogenous signals (funding rates, on-chain metrics)
