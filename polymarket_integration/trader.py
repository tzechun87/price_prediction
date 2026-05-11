"""
Trade execution logic.

Converts an ETHPredictor Prediction into Polymarket orders, applying
risk management rules before submitting anything.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .markets import Market
from .predictor import Prediction

logger = logging.getLogger(__name__)


@dataclass
class TradeDecision:
    """The outcome of evaluating a single market against a prediction."""

    market: Market
    action: str          # "BUY_YES", "BUY_NO", or "SKIP"
    token_id: str        # token to buy (if action != "SKIP")
    token_price: float   # mid-market price of the token
    amount_usdc: float   # USDC to spend
    reason: str          # human-readable explanation


class Trader:
    """Converts predictions into trade decisions and optionally executes them."""

    def __init__(
        self,
        client,
        max_trade_usdc: float = 10.0,
        min_move_threshold: float = 0.01,
        min_token_price: float = 0.10,
        max_token_price: float = 0.85,
        dry_run: bool = True,
    ) -> None:
        self._client = client
        self.max_trade_usdc = max_trade_usdc
        self.min_move_threshold = min_move_threshold
        self.min_token_price = min_token_price
        self.max_token_price = max_token_price
        self.dry_run = dry_run

        if dry_run:
            logger.info(
                "Trader running in DRY-RUN mode -- no real orders will be placed."
            )

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def evaluate_markets(
        self, prediction: Prediction, markets: list[Market]
    ) -> list[TradeDecision]:
        """Score each market against the prediction and return all decisions."""
        if abs(prediction.predicted_change_pct) < self.min_move_threshold:
            logger.info(
                "Predicted move %.2f%% is below threshold %.2f%% -- skipping all markets.",
                prediction.predicted_change_pct * 100,
                self.min_move_threshold * 100,
            )
            return [
                TradeDecision(
                    market=m,
                    action="SKIP",
                    token_id="",
                    token_price=0.0,
                    amount_usdc=0.0,
                    reason=f"Predicted move {prediction.predicted_change_pct:+.2%} below threshold",
                )
                for m in markets
            ]

        decisions = [self._evaluate_single(prediction, m) for m in markets]
        return decisions

    def execute_decisions(self, decisions: list[TradeDecision]) -> list[dict]:
        """Submit orders for all BUY decisions.  Logs a summary."""
        results = []
        buy_decisions = [d for d in decisions if d.action.startswith("BUY")]

        if not buy_decisions:
            logger.info("No actionable trade decisions -- nothing to execute.")
            return results

        balance = self._client.get_balance()
        logger.info("Wallet USDC balance: %.2f", balance)

        for decision in buy_decisions:
            logger.info(
                "[%s] %s | token price=%.4f | amount=%.2f USDC | %s",
                decision.action,
                decision.market.question[:80],
                decision.token_price,
                decision.amount_usdc,
                decision.reason,
            )

            if self.dry_run:
                results.append({"dry_run": True, "decision": decision})
                continue

            if balance < decision.amount_usdc:
                logger.warning(
                    "Insufficient balance (%.2f USDC) for %.2f USDC trade -- skipping.",
                    balance,
                    decision.amount_usdc,
                )
                continue

            try:
                resp = self._client.place_limit_order(
                    token_id=decision.token_id,
                    side="BUY",
                    price=decision.token_price,
                    size_usdc=decision.amount_usdc,
                )
                balance -= decision.amount_usdc
                results.append(resp)
            except Exception as exc:
                logger.error(
                    "Order placement failed for market '%s': %s",
                    decision.market.question[:60],
                    exc,
                )

        return results

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _evaluate_single(
        self, prediction: Prediction, market: Market
    ) -> TradeDecision:
        """Decide whether to BUY_YES, BUY_NO, or SKIP a single market."""
        yes_price = market.yes_price

        # Reject if we couldn't get a price
        if yes_price is None:
            return TradeDecision(
                market=market,
                action="SKIP",
                token_id="",
                token_price=0.0,
                amount_usdc=0.0,
                reason="Could not fetch YES token price",
            )

        no_price = 1.0 - yes_price

        # ---- Determine which outcome aligns with our prediction ----
        bullish = prediction.predicted_change_pct > 0  # model expects ETH to rise

        if market.strike_price is not None:
            predicted_above_strike = prediction.predicted_price > market.strike_price
            if market.is_above_market:
                buy_yes = predicted_above_strike
            elif market.is_below_market:
                buy_yes = not predicted_above_strike
            else:
                buy_yes = bullish
        else:
            # No clear strike price -- use directional signal only
            buy_yes = bullish

        # ---- Select token and price ----
        if buy_yes:
            token_id = market.yes_token_id
            token_price = yes_price
            action = "BUY_YES"
        else:
            token_id = market.no_token_id
            token_price = no_price
            action = "BUY_NO"

        # ---- Apply price filters ----
        if token_price < self.min_token_price:
            return TradeDecision(
                market=market,
                action="SKIP",
                token_id="",
                token_price=token_price,
                amount_usdc=0.0,
                reason=f"Token price {token_price:.3f} below minimum {self.min_token_price:.3f}",
            )
        if token_price > self.max_token_price:
            return TradeDecision(
                market=market,
                action="SKIP",
                token_id="",
                token_price=token_price,
                amount_usdc=0.0,
                reason=f"Token price {token_price:.3f} above maximum {self.max_token_price:.3f}",
            )

        # ---- Size the trade ----
        amount_usdc = self._compute_position_size(prediction, token_price)

        reason = (
            f"Model predicts ETH {prediction.direction} "
            f"({prediction.predicted_change_pct:+.2%}); "
            f"strike=${market.strike_price:,.0f}" if market.strike_price else
            f"Model predicts ETH {prediction.direction} "
            f"({prediction.predicted_change_pct:+.2%})"
        )

        return TradeDecision(
            market=market,
            action=action,
            token_id=token_id,
            token_price=token_price,
            amount_usdc=amount_usdc,
            reason=reason,
        )

    def _compute_position_size(
        self, prediction: Prediction, token_price: float
    ) -> float:
        """Scale trade size based on predicted move magnitude (Kelly-inspired)."""
        move_magnitude = abs(prediction.predicted_change_pct)
        confidence = min(move_magnitude / 0.10, 1.0)
        return round(self.max_trade_usdc * confidence, 2)
