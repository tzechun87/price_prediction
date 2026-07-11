---
tags: [project, equities]
---

# Gold / AAPL Signal Strategy

Source: `Untitled2.ipynb` · Home: [[Dashboard]]

Exploratory notebook (unrenamed — still "Untitled2"). Pulls hourly AAPL data
and separately gold futures data via `yfinance`, builds RSI/MACD features,
and trains a [[Random Forest Classifier]] to predict a next-day buy/hold
signal, then tracks portfolio value and cumulative returns.

## Pipeline (as written)

1. Pull AAPL hourly data (3mo, 1h interval) — appears to be a scratch check, not used downstream.
2. Pull gold futures daily data; compute RSI, MACD features.
3. Train a `RandomForestClassifier` to predict `Predicted_Target` (next-day direction).
4. Map prediction → `Signal` column: `Buy` if target == 1, else `Hold/Sell`.
5. Track `Portfolio_Value`, compute daily/cumulative returns, total return.
6. **Unfinished:** Monte Carlo simulation to evaluate the strategy (last cell is just a task header, no implementation).

## Known issues

- Mixes two instruments (AAPL hourly, gold futures daily) in one notebook without a clear reason — AAPL pull looks unused by the modeling section.
- `ta-lib` install cell (`wget` + compile from source) is fragile in Colab/CI and duplicated by a separate `pip install ta` — pick one.
- No train/test split shown before fitting the classifier in the excerpt reviewed; verify look-ahead bias isn't leaking into `Predicted_Target`.

## Next steps

- [ ] Decide: keep as single-asset (gold) notebook, or split AAPL exploration into its own file
- [ ] Implement the Monte Carlo simulation subtask
- [ ] Rename file to something descriptive (e.g. `Gold_Signal_RandomForest.ipynb`)
- [ ] Add an explicit train/test split and check for leakage in signal labeling
