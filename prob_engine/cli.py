"""CLI entry point: python -m prob_engine.cli --query "..." --fair-prob 0.62

Always runs in paper-trading mode unless both --live is passed AND
PROB_ENGINE_DRY_RUN=false is set in the environment -- see
execution/engine.py for why that double gate exists.
"""

from __future__ import annotations

import argparse
import logging

from prob_engine.config import Settings
from prob_engine.orchestrator import ProbabilityEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Probability Engine")
    parser.add_argument("--query", required=True, help="text to match markets across venues")
    parser.add_argument(
        "--fair-prob", type=float, required=True,
        help="your fair probability estimate for the YES outcome, in [0, 1]",
    )
    parser.add_argument("--bankroll", type=float, default=100.0, help="bankroll in USD")
    parser.add_argument(
        "--live", action="store_true",
        help="confirm placing a real order (still requires PROB_ENGINE_DRY_RUN=false)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    settings = Settings.from_env()
    engine = ProbabilityEngine.build(settings=settings, bankroll_usd=args.bankroll)
    result = engine.run_once(args.query, args.fair_prob, confirm_live=args.live)

    if result is None:
        print("No opportunity cleared the minimum edge threshold.")
        return

    mode = "DRY RUN" if result.dry_run else "LIVE"
    print(
        f"[{mode}] {result.request.venue.value} {result.request.market_id} "
        f"{result.request.side.value} ${result.request.size_usd:.2f} @ {result.request.limit_price:.3f} "
        f"-> accepted={result.accepted} order_id={result.venue_order_id}"
    )


if __name__ == "__main__":
    main()
