# ETH Price Prediction with LSTM & GRU (Colab-Ready)

This notebook downloads **ETH-USD** historical data, engineers technical features, builds time-series sequences, and trains two deep learning models:

- **LSTM** (Long Short-Term Memory)
- **GRU** (Gated Recurrent Unit)

We compare their accuracy on a holdout test set and visualize predictions vs. actuals.

**Quick tips**
- Runtime → *Change runtime type* → *GPU* (optional but faster)
- You can tweak the lookback window, features, and model sizes in the **Config** cell
- Default target is **next-day Close** (horizon=1); you can change to multi-step

## Project dashboard

[`obsidian/`](obsidian/) is an Obsidian vault documenting this repo — model
configs, known issues, TODOs, and an experiment log. Open `obsidian/` as a
vault in Obsidian, or start at [`obsidian/Dashboard.md`](obsidian/Dashboard.md).
