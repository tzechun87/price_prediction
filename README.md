# ETH Price Prediction with LSTM & GRU (Colab-Ready)

This notebook downloads **ETH-USD** historical data, engineers technical features, builds time-series sequences, and trains two deep learning models:

- **LSTM** (Long Short-Term Memory)
- **GRU** (Gated Recurrent Unit)

We compare their accuracy on a holdout test set and visualize predictions vs. actuals.

**Quick tips**
- Runtime → *Change runtime type* → *GPU* (optional but faster)
- You can tweak the lookback window, features, and model sizes in the **Config** cell
- Default target is **next-day Close** (horizon=1); you can change to multi-step

## 🤖 Optional: Claude AI commentary

After training, the notebook can send the metrics and recent predictions to Claude for a plain-English analysis.

- **Billing:** this uses the **Claude API**, which is pay-as-you-go and billed separately from a claude.ai Pro/Max subscription. Add credits at [console.anthropic.com](https://console.anthropic.com) and set a **monthly spend limit** under *Settings → Limits*.
- **Key:** create an API key in the Console and add it to Colab's 🔑 **Secrets** as `ANTHROPIC_API_KEY`. Never hard-code it in the notebook.
- Each run is one request, so the cost per run is small.
