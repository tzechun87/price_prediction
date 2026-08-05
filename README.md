# ETH Price Prediction with LSTM & GRU (Colab-Ready)

This notebook downloads **ETH-USD** historical data, engineers technical features, builds time-series sequences, and trains two deep learning models:

- **LSTM** (Long Short-Term Memory)
- **GRU** (Gated Recurrent Unit)

We compare their accuracy on a holdout test set and visualize predictions vs. actuals.

**Quick tips**
- Runtime → *Change runtime type* → *GPU* (optional but faster)
- You can tweak the lookback window, features, and model sizes in the **Config** cell
- Default target is **next-day Close** (horizon=1); you can change to multi-step

## AI Probability Engine

`prob_engine/` is a separate, standalone module: it pulls binary-market
quotes from World.xyz, Polymarket, and Kalshi, scores them against a
fair-probability estimate, and routes the best expected-value opportunity to
an execution engine (paper trading by default). See
[`prob_engine/README.md`](prob_engine/README.md) for setup and usage.
