---
tags: [model]
---

# Random Forest Classifier

Used in: [[Gold-AAPL Signal Strategy (Untitled2)]]

`sklearn.ensemble.RandomForestClassifier` trained on RSI/MACD-derived
features to predict a binary next-day direction (`Predicted_Target`), which
is then mapped to a `Buy` / `Hold-Sell` signal. Hyperparameters and
train/test split are not yet pinned down in the notebook — see the open
issues in [[Gold-AAPL Signal Strategy (Untitled2)]].
