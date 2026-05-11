#!/usr/bin/env python3
"""
paper_trade.py -- Self-contained Polymarket ETH paper trading simulation.

Requires only the `requests` library (no pandas / numpy / tensorflow).

Pipeline:
  1. Fetch recent ETH/USDT OHLCV from Binance public API
  2. Compute EMA-12/26 trend signal -> next-day price estimate
  3. Search Polymarket Gamma API for active ETH price markets
  4. Decide BUY_YES / BUY_NO for each market
  5. Print the trade table (no real orders are placed)
"""

from __future__ import annotations

import json
import logging
import re
import sys
from typing import Optional

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("paper_trade")

# ------------------------------------------------------------------ #
# Configuration
# ------------------------------------------------------------------ #
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
GAMMA_MARKETS_URL  = "https://gamma-api.polymarket.com/markets"

# ------------------------------------------------------------------ #
# Mock data for offline / air-gapped environments
# ------------------------------------------------------------------ #
# Simulated 60-day ETH close prices (gentle uptrend scenario)
_MOCK_CLOSES: list[float] = [
    1_580, 1_592, 1_605, 1_598, 1_612, 1_625, 1_619, 1_633, 1_648, 1_641,
    1_655, 1_670, 1_663, 1_677, 1_692, 1_685, 1_699, 1_714, 1_707, 1_721,
    1_736, 1_729, 1_743, 1_758, 1_751, 1_765, 1_780, 1_773, 1_787, 1_802,
    1_795, 1_809, 1_824, 1_817, 1_831, 1_846, 1_839, 1_853, 1_868, 1_861,
    1_875, 1_890, 1_883, 1_897, 1_912, 1_905, 1_919, 1_934, 1_927, 1_941,
    1_956, 1_949, 1_963, 1_978, 1_971, 1_985, 2_000, 1_993, 2_007, 2_015,
]

_MOCK_MARKETS: list[dict] = [
    {
        "conditionId": "mock-001",
        "question": "Will ETH be above $2,000 on April 30, 2026?",
        "tokens": [
            {"outcome": "YES", "token_id": "mock-yes-001", "price": "0.52"},
            {"outcome": "NO",  "token_id": "mock-no-001",  "price": "0.48"},
        ],
    },
    {
        "conditionId": "mock-002",
        "question": "Will ETH reach $2,200 by end of April 2026?",
        "tokens": [
            {"outcome": "YES", "token_id": "mock-yes-002", "price": "0.27"},
            {"outcome": "NO",  "token_id": "mock-no-002",  "price": "0.73"},
        ],
    },
    {
        "conditionId": "mock-003",
        "question": "Will ETH price be above $1,800 on May 1, 2026?",
        "tokens": [
            {"outcome": "YES", "token_id": "mock-yes-003", "price": "0.78"},
            {"outcome": "NO",  "token_id": "mock-no-003",  "price": "0.22"},
        ],
    },
    {
        "conditionId": "mock-004",
        "question": "Will Ethereum close below $1,900 this week?",
        "tokens": [
            {"outcome": "YES", "token_id": "mock-yes-004", "price": "0.31"},
            {"outcome": "NO",  "token_id": "mock-no-004",  "price": "0.69"},
        ],
    },
    {
        "conditionId": "mock-005",
        "question": "Will ETH exceed $2,500 in April 2026?",
        "tokens": [
            {"outcome": "YES", "token_id": "mock-yes-005", "price": "0.12"},
            {"outcome": "NO",  "token_id": "mock-no-005",  "price": "0.88"},
        ],
    },
]

MAX_TRADE_USDC     = 10.0    # max USDC per simulated trade
MIN_MOVE_THRESHOLD = 0.005   # 0.5% minimum predicted move to act
MIN_TOKEN_PRICE    = 0.10    # skip tokens below this price
MAX_TOKEN_PRICE    = 0.90    # skip tokens above this price
PAPER_BALANCE      = 10_000  # simulated wallet balance (USDC)


# ================================================================== #
# Step 1 -- Fetch ETH OHLCV from Binance (public, no key)
# ================================================================== #

def fetch_eth_closes(n: int = 60, mock: bool = False) -> list[float]:
    """Return the last ``n`` daily ETH/USDT closing prices.

    Pass ``mock=True`` (or if live fetch fails) to use built-in simulated data.
    """
    if mock:
        log.info("Using simulated ETH price data (mock mode).")
        return _MOCK_CLOSES[-n:]

    params = {
        "symbol": "ETHUSDT",
        "interval": "1d",
        "limit": n + 1,
    }
    resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=10)
    resp.raise_for_status()
    klines = resp.json()
    closes = [float(k[4]) for k in klines]
    return closes[:-1]


# ================================================================== #
# Step 2 -- EMA trend predictor (pure Python)
# ================================================================== #

def ema(values: list[float], span: int) -> list[float]:
    """Compute exponential moving average (same formula as pandas ewm)."""
    k = 2.0 / (span + 1)
    result = [values[0]]
    for v in values[1:]:
        result.append(v * k + result[-1] * (1 - k))
    return result


def predict_next_price(closes: list[float]) -> tuple[float, float, str]:
    """Return (current_price, predicted_price, model_label)."""
    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)

    current   = closes[-1]
    e12, e26  = ema12[-1], ema26[-1]

    # Normalised momentum: how far short EMA is above/below long EMA
    momentum  = (e12 - e26) / e26

    # Dampen: assume ~50% of the momentum persists overnight
    predicted = current * (1.0 + momentum * 0.5)

    return current, predicted, "ema_trend_fallback"


# ================================================================== #
# Step 3 -- Fetch Polymarket ETH markets (Gamma API, no auth)
# ================================================================== #

_ETH_RE    = re.compile(r"\beth(?:ereum)?\b", re.IGNORECASE)
_PRICE_RE  = re.compile(r"\b(?:price|above|below|higher|lower|reach|exceed)\b", re.IGNORECASE)
_STRIKE_RE = re.compile(
    r"\$\s?([\d,]+(?:\.\d+)?)"
    r"|(?:above|below|over|under|reach|exceed)\s+\$?\s?([\d,]+(?:\.\d+)?)"
    r"|([\d,]+(?:\.\d+)?)\s?(?:usdc|usd|dollars?)\b",
    re.IGNORECASE,
)


def extract_strike(question: str) -> Optional[float]:
    m = _STRIKE_RE.search(question)
    if m:
        raw = next(g for g in m.groups() if g is not None)
        try:
            return float(raw.replace(",", ""))
        except ValueError:
            pass
    return None


def is_above_market(question: str) -> bool:
    return bool(re.search(r"\b(?:above|higher|exceed|over|reach)\b", question, re.IGNORECASE))


def fetch_eth_markets(current_price: float, max_results: int = 15, mock: bool = False) -> list[dict]:
    """Return Polymarket markets related to ETH price near current_price."""
    if mock:
        log.info("Using simulated Polymarket market data (mock mode).")
        raw_list = _MOCK_MARKETS
    else:
        candidates: dict[str, dict] = {}
        for kw in ("ETH price", "Ethereum price", "ETH above", "ETH below"):
            try:
                resp = requests.get(
                    GAMMA_MARKETS_URL,
                    params={"_c": kw, "active": "true", "closed": "false", "limit": 50},
                    timeout=10,
                )
                resp.raise_for_status()
                data = resp.json()
                items = data if isinstance(data, list) else data.get("markets", [])
                for m in items:
                    cid = m.get("conditionId") or m.get("id", "")
                    if cid:
                        candidates[cid] = m
            except Exception as exc:
                log.warning("Gamma search '%s' failed: %s", kw, exc)
        log.info("Fetched %d unique candidate markets from Gamma.", len(candidates))
        raw_list = list(candidates.values())

    result = []
    lo, hi = current_price * 0.70, current_price * 1.30

    for m in raw_list[:max_results * 3]:
        question = m.get("question", "")
        if not (_ETH_RE.search(question) and _PRICE_RE.search(question)):
            continue

        tokens = m.get("tokens", [])
        yes_tok = next((t for t in tokens if t.get("outcome", "").upper() == "YES"), None)
        no_tok  = next((t for t in tokens if t.get("outcome", "").upper() == "NO"),  None)
        if not yes_tok or not no_tok:
            continue

        strike = extract_strike(question)
        if strike is not None and not (lo <= strike <= hi):
            continue

        yes_price = _get_token_price(yes_tok, m)
        if yes_price is None:
            continue
        if not (MIN_TOKEN_PRICE < yes_price < MAX_TOKEN_PRICE):
            continue

        result.append({
            "condition_id":  m.get("conditionId") or m.get("id", ""),
            "question":      question,
            "yes_token_id":  yes_tok.get("token_id") or yes_tok.get("tokenId"),
            "no_token_id":   no_tok.get("token_id")  or no_tok.get("tokenId"),
            "yes_price":     yes_price,
            "strike":        strike,
            "above_market":  is_above_market(question),
        })

        if len(result) >= max_results:
            break

    return result


def _get_token_price(token: dict, market: dict) -> Optional[float]:
    """Extract YES token price from Gamma API fields (several formats used)."""
    # Format 1: token["price"]
    if "price" in token:
        try:
            return float(token["price"])
        except (ValueError, TypeError):
            pass

    # Format 2: market["outcomePrices"] = ["0.62", "0.38"]
    outcome_prices = market.get("outcomePrices")
    if isinstance(outcome_prices, (list, str)):
        if isinstance(outcome_prices, str):
            try:
                outcome_prices = json.loads(outcome_prices)
            except json.JSONDecodeError:
                outcome_prices = []
        tokens = market.get("tokens", [])
        for i, tok in enumerate(tokens):
            if tok.get("outcome", "").upper() == "YES" and i < len(outcome_prices):
                try:
                    return float(outcome_prices[i])
                except (ValueError, TypeError):
                    pass

    return None


# ================================================================== #
# Step 4 -- Trade decision logic
# ================================================================== #

def decide(
    current: float,
    predicted: float,
    markets: list[dict],
) -> list[dict]:
    """Return a list of trade decisions."""
    change_pct = (predicted - current) / current
    bullish    = change_pct > 0

    if abs(change_pct) < MIN_MOVE_THRESHOLD:
        log.info(
            "Predicted move %.3f%% is below threshold %.3f%% -- skipping all markets.",
            change_pct * 100, MIN_MOVE_THRESHOLD * 100,
        )
        return [
            {**m, "action": "SKIP", "amount_usdc": 0.0,
             "reason": f"Move {change_pct:+.3%} below threshold"}
            for m in markets
        ]

    decisions = []
    for m in markets:
        yes_price = m["yes_price"]
        no_price  = 1.0 - yes_price

        if m["strike"] is not None:
            pred_above = predicted > m["strike"]
            buy_yes = pred_above if m["above_market"] else not pred_above
        else:
            buy_yes = bullish

        token_price = yes_price if buy_yes else no_price
        action      = "BUY_YES" if buy_yes else "BUY_NO"
        token_id    = m["yes_token_id"] if buy_yes else m["no_token_id"]

        if token_price < MIN_TOKEN_PRICE or token_price > MAX_TOKEN_PRICE:
            decisions.append({
                **m, "action": "SKIP", "amount_usdc": 0.0,
                "token_price": token_price,
                "reason": f"Token price {token_price:.3f} out of range",
            })
            continue

        # Kelly-inspired sizing: 10%+ move -> 100% of max
        confidence  = min(abs(change_pct) / 0.10, 1.0)
        amount_usdc = round(MAX_TRADE_USDC * confidence, 2)

        strike_str = f"strike=${m['strike']:,.0f}" if m["strike"] else "no strike"
        reason = (
            f"ETH predicted {'UP' if bullish else 'DOWN'} "
            f"{change_pct:+.2%} | {strike_str}"
        )

        decisions.append({
            **m,
            "action":       action,
            "token_id":     token_id,
            "token_price":  token_price,
            "amount_usdc":  amount_usdc,
            "reason":       reason,
        })

    return decisions


# ================================================================== #
# Main
# ================================================================== #

def main() -> int:
    mock_mode = "--mock" in sys.argv

    # 1. ETH price data
    log.info("Fetching ETH price history from Binance ...")
    try:
        closes = fetch_eth_closes(60, mock=mock_mode)
    except Exception as exc:
        log.warning("Live fetch failed (%s) -- falling back to mock data.", exc)
        closes = fetch_eth_closes(60, mock=True)
        mock_mode = True

    current, predicted, model = predict_next_price(closes)
    change_pct = (predicted - current) / current

    log.info(
        "[%s] Current ETH: $%.2f | Predicted: $%.2f | Change: %+.2f%%",
        model, current, predicted, change_pct * 100,
    )

    # 2. Polymarket markets
    log.info("Searching Polymarket for ETH price markets near $%.2f ...", current)
    try:
        markets = fetch_eth_markets(current, mock=mock_mode)
    except Exception as exc:
        log.warning("Live market fetch failed (%s) -- falling back to mock data.", exc)
        markets = fetch_eth_markets(current, mock=True)
        mock_mode = True

    if not markets:
        log.warning("No suitable ETH price markets found on Polymarket.")
        return 0

    log.info("Found %d relevant markets.", len(markets))

    # 3. Decisions
    decisions = decide(current, predicted, markets)

    # 4. Print summary table
    print()
    data_src = "SIMULATED DATA" if mock_mode else "LIVE DATA"
    print("=" * 76)
    print(f"  PAPER TRADE SIMULATION  --  DRY RUN / {data_src} (no real orders)")
    print(f"  Model : {model}")
    print(f"  ETH   : current=${current:,.2f}  predicted=${predicted:,.2f}  "
          f"({change_pct*100:+.2f}%)")
    print(f"  Wallet: {PAPER_BALANCE:,} USDC (simulated)")
    print("=" * 76)
    print(f"  {'ACTION':<10} {'AMOUNT':>8}  {'PRICE':>6}  MARKET QUESTION")
    print("  " + "-" * 70)

    spent = 0.0
    for d in decisions:
        q = d["question"][:58]
        if d["action"] == "SKIP":
            print(f"  {'SKIP':<10} {'':>8}  {'':>6}  {q}")
        else:
            print(
                f"  {d['action']:<10} {d['amount_usdc']:>7.2f}$  "
                f"{d['token_price']:>5.3f}  {q}"
            )
            spent += d["amount_usdc"]

    print("  " + "-" * 70)
    buy_count = sum(1 for d in decisions if d["action"].startswith("BUY"))
    print(f"  {buy_count} trade(s) | total simulated spend: ${spent:.2f} USDC")
    print("=" * 76)
    print()
    log.info("Paper trade complete. Set DRY_RUN=false to place real orders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
