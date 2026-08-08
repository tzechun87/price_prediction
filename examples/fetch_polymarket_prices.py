"""Example: fetch Polymarket market data, handling geoblocking gracefully.

Usage:
    python examples/fetch_polymarket_prices.py [market-slug]

If Polymarket geoblocks the request (e.g. you're running from the US) and
no proxy is configured, this prints guidance instead of a raw traceback.
Set POLYMARKET_PROXY=http://user:pass@host:port to route around the block.
"""

import sys

from polymarket import PolymarketClient, PolymarketGeoblockedError


def main() -> int:
    slug = sys.argv[1] if len(sys.argv) > 1 else None
    client = PolymarketClient()

    try:
        if slug:
            markets = client.get_market(slug)
        else:
            markets = client.get_markets(limit=5)
    except PolymarketGeoblockedError as exc:
        print(f"Could not reach Polymarket: {exc}")
        return 1

    for market in markets:
        print(market.get("slug"), "-", market.get("question"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
