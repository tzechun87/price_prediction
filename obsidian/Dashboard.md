---
tags: [dashboard]
---

# 📊 Price Prediction — Creator Dashboard

Home base for the `price_prediction` repo. Links below are Obsidian
`[[wiki-links]]` — click through in graph view or the vault sidebar.

## Projects

| Project | Asset | Status |
|---|---|---|
| [[ETH Price Prediction (LSTM-GRU)]] | ETH-USD | ✅ Runs end-to-end; signal viz has open bugs |
| [[Gold-AAPL Signal Strategy (Untitled2)]] | AAPL / Gold futures | 🚧 Exploratory, Monte Carlo step unfinished |

## Models

- [[LSTM]]
- [[GRU]]
- [[Random Forest Classifier]]

## Notes

- [[Feature Engineering]]
- [[Trading Strategy]]
- [[Experiment Log]]

## Open TODOs

- [ ] Fix `rmse_g` / `rmse_l` undefined-variable bug in [[ETH Price Prediction (LSTM-GRU)]] signal section
- [ ] Collapse the duplicated "Generate signals retry 1" cells into a single clean cell
- [ ] Finish the Monte Carlo simulation subtask in [[Gold-AAPL Signal Strategy (Untitled2)]]
- [ ] Add a `requirements.txt` / environment spec (deps currently installed ad hoc via `pip install` cells)
- [ ] Rename `Untitled2.ipynb` and give it a README section of its own
- [ ] Log real run results (RMSE/MAE/MAPE per model) into [[Experiment Log]]

## Repo Map

- `ETH_Price_Prediction_LSTM_GRU.ipynb` → [[ETH Price Prediction (LSTM-GRU)]]
- `Untitled2.ipynb` → [[Gold-AAPL Signal Strategy (Untitled2)]]
- `README.md` — top-level project README (ETH notebook only)
