#!/usr/bin/env python3
"""
predict_and_trade.py -- Polymarket ETH price betting bot.

Usage
-----
# Dry-run (default): shows what trades would be placed, no real orders
python predict_and_trade.py

# Live trading (real USDC at stake!)
DRY_RUN=false python predict_and_trade.py

# Override max spend per trade
MAX_TRADE_USDC=5.0 python predict_and_trade.py

Environment variables (see .env.example for full list):
    POLYMARKET_PRIVATE_KEY  -- required for order placement
    DRY_RUN                 -- "true" (default) or "false"
    MAX_TRADE_USDC          -- max USDC per trade (default: 10.0)
    MIN_MOVE_THRESHOLD      -- min predicted % move to act (default: 0.01)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# ------------------------------------------------------------------ #
# Logging setup (before any imports that might emit logs)
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("predict_and_trade")


def main() -> int:
    # ------------------------------------------------------------------ #
    # Load .env file if present
    # ------------------------------------------------------------------ #
    try:
        from dotenv import load_dotenv

        env_path = Path(".env")
        if env_path.exists():
            load_dotenv(env_path)
            logger.info("Loaded environment variables from .env")
    except ImportError:
        logger.debug("python-dotenv not installed; skipping .env loading.")

    # ------------------------------------------------------------------ #
    # Build configuration
    # ------------------------------------------------------------------ #
    from polymarket_integration.config import Config

    try:
        cfg = Config.from_env()
    except EnvironmentError as exc:
        logger.error("%s", exc)
        return 1

    logger.info(
        "Config loaded -- dry_run=%s  max_trade=%.2f USDC  threshold=%.2f%%",
        cfg.dry_run,
        cfg.max_trade_usdc,
        cfg.min_move_threshold * 100,
    )

    # ------------------------------------------------------------------ #
    # Step 1: Generate ETH price prediction
    # ------------------------------------------------------------------ #
    from polymarket_integration.predictor import ETHPredictor

    predictor = ETHPredictor(
        artifacts_dir=cfg.artifacts_dir,
        eth_ticker=cfg.eth_ticker,
        lookback_days=cfg.lookback_days,
        sequence_length=cfg.sequence_length,
    )

    logger.info("Generating ETH price prediction ...")
    try:
        prediction = predictor.predict()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.error("Prediction failed: %s", exc, exc_info=True)
        return 1

    logger.info("%s", prediction)

    # ------------------------------------------------------------------ #
    # Step 2: Connect to Polymarket
    # ------------------------------------------------------------------ #
    from polymarket_integration.client import PolymarketClient

    client = PolymarketClient(
        gamma_host=cfg.gamma_host,
        clob_host=cfg.clob_host,
        private_key=cfg.private_key,
        chain_id=cfg.chain_id,
    )

    # ------------------------------------------------------------------ #
    # Step 3: Discover relevant ETH price markets
    # ------------------------------------------------------------------ #
    from polymarket_integration.markets import MarketFinder

    finder = MarketFinder(client)
    logger.info(
        "Searching Polymarket for ETH price markets near $%.2f ...",
        prediction.current_price,
    )
    try:
        markets = finder.find_eth_price_markets(
            current_eth_price=prediction.current_price,
            max_results=10,
        )
    except Exception as exc:
        logger.error("Market discovery failed: %s", exc, exc_info=True)
        return 1

    if not markets:
        logger.warning("No suitable ETH price markets found on Polymarket.")
        return 0

    logger.info("Evaluating %d markets ...", len(markets))
    for m in markets:
        logger.info(
            "  * [YES=%.3f] %s",
            m.yes_price if m.yes_price is not None else float("nan"),
            m.question,
        )

    # ------------------------------------------------------------------ #
    # Step 4: Evaluate markets -> trade decisions
    # ------------------------------------------------------------------ #
    from polymarket_integration.trader import Trader

    trader = Trader(
        client=client,
        max_trade_usdc=cfg.max_trade_usdc,
        min_move_threshold=cfg.min_move_threshold,
        min_token_price=cfg.min_token_price,
        max_token_price=cfg.max_token_price,
        dry_run=cfg.dry_run,
    )

    decisions = trader.evaluate_markets(prediction, markets)

    # ------------------------------------------------------------------ #
    # Step 5: Print decision summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 72)
    print(f"  ETH Prediction: {prediction}")
    print("=" * 72)
    print(f"  {'ACTION':<10} {'AMOUNT':>8}  {'PRICE':>7}  MARKET QUESTION")
    print("  " + "-" * 68)
    for d in decisions:
        if d.action == "SKIP":
            print(f"  {'SKIP':<10} {'':>8}  {'':>7}  {d.market.question[:60]}")
        else:
            print(
                f"  {d.action:<10} {d.amount_usdc:>7.2f}$  {d.token_price:>6.3f}  "
                f"{d.market.question[:60]}"
            )
    print("=" * 72 + "\n")

    # ------------------------------------------------------------------ #
    # Step 6: Execute trades
    # ------------------------------------------------------------------ #
    results = trader.execute_decisions(decisions)
    actionable = [d for d in decisions if d.action.startswith("BUY")]

    if cfg.dry_run:
        logger.info(
            "DRY-RUN complete. %d trade(s) would have been placed. "
            "Set DRY_RUN=false to trade for real.",
            len(actionable),
        )
    else:
        logger.info("%d order(s) submitted.", len(results))

    return 0


if __name__ == "__main__":
    sys.exit(main())
