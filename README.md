# ETH Price Prediction with LSTM & GRU (Colab-Ready)

This notebook downloads **ETH-USD** historical data, engineers technical features, builds time-series sequences, and trains two deep learning models:

- **LSTM** (Long Short-Term Memory)
- **GRU** (Gated Recurrent Unit)

We compare their accuracy on a holdout test set and visualize predictions vs. actuals.

**Quick tips**
- Runtime → *Change runtime type* → *GPU* (optional but faster)
- You can tweak the lookback window, features, and model sizes in the **Config** cell
- Default target is **next-day Close** (horizon=1); you can change to multi-step

## Polymarket integration

The `polymarket/` package is a small client for Polymarket's public Gamma
and CLOB REST APIs, used to pull prediction-market data (e.g. ETH price
markets) alongside the price history used for training.

Polymarket restricts access from certain jurisdictions (including the
United States). Blocked requests come back as an HTTP 403/451, or as an
HTTP 200 whose body is a CloudFront/WAF block page instead of JSON. The
client detects both cases and raises a clear `PolymarketGeoblockedError`
instead of failing on a confusing JSON-decode error.

```python
from polymarket import PolymarketClient, PolymarketGeoblockedError

client = PolymarketClient()
try:
    markets = client.get_markets(limit=5)
except PolymarketGeoblockedError as exc:
    print(exc)  # explains the block and how to work around it
```

To work around a geoblock, set the `POLYMARKET_PROXY` environment variable
(or pass `proxy=...` to `PolymarketClient`) to a proxy located in a
supported region — the client retries once through that proxy before
raising:

```bash
export POLYMARKET_PROXY=http://user:pass@host:port
python examples/fetch_polymarket_prices.py
```

Run the tests with:

```bash
python -m unittest tests/test_polymarket_client.py -v
```
