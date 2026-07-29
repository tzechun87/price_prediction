# ETH Price Prediction with LSTM & GRU (Colab-Ready)

This notebook downloads **ETH-USD** historical data, engineers technical features, builds time-series sequences, and trains two deep learning models:

- **LSTM** (Long Short-Term Memory)
- **GRU** (Gated Recurrent Unit)

We compare their accuracy on a holdout test set and visualize predictions vs. actuals.

**Quick tips**
- Runtime → *Change runtime type* → *GPU* (optional but faster)
- You can tweak the lookback window, features, and model sizes in the **Config** cell
- Default target is **next-day Close** (horizon=1); you can change to multi-step

## Trading System Scaffold

`trading_system/` is a separate, self-contained scaffold for a crypto
prediction-market trading system (BTC/ETH/SOL UP/DOWN markets). It runs
end-to-end against a simulated data source — no live credentials or order
placement. See [ARCHITECTURE.md](ARCHITECTURE.md) for the layer-by-layer
design, or run it directly:

```
python -m trading_system.main --ticks 300 --seed 7
python -m pytest tests/  # requires: pip install -r requirements-dev.txt
```
