"""
Polymarket API client.

Wraps both the Gamma (market data) API and the CLOB (trading) API.
Authentication uses the py-clob-client library which handles L1/L2 key
derivation and order signing transparently.
"""

from __future__ import annotations

import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)


class PolymarketClient:
    """Thin wrapper around the Polymarket Gamma and CLOB REST APIs."""

    def __init__(
        self,
        gamma_host: str,
        clob_host: str,
        private_key: str,
        chain_id: int = 137,
    ) -> None:
        self.gamma_host = gamma_host.rstrip("/")
        self.clob_host = clob_host.rstrip("/")
        self._private_key = private_key
        self.chain_id = chain_id
        self._clob_client: Any = None  # lazy-init

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _clob(self):
        """Return an authenticated py-clob-client ClobClient (lazy init)."""
        if self._clob_client is None:
            try:
                from py_clob_client.client import ClobClient
                from py_clob_client.clob_types import ApiCreds
            except ImportError as exc:
                raise ImportError(
                    "py-clob-client is required for trading. "
                    "Install it with: pip install py-clob-client"
                ) from exc

            client = ClobClient(
                host=self.clob_host,
                key=self._private_key,
                chain_id=self.chain_id,
            )

            # Derive / create L2 API credentials if they don't exist yet.
            try:
                creds = client.create_or_derive_api_creds()
                client.set_api_creds(creds)
                logger.info("CLOB client authenticated (L2 creds derived).")
            except Exception as exc:
                logger.warning(
                    "Could not derive L2 API creds automatically: %s. "
                    "Order placement will fail if credentials are needed.",
                    exc,
                )

            self._clob_client = client

        return self._clob_client

    def _gamma_get(self, path: str, params: dict | None = None) -> Any:
        url = f"{self.gamma_host}/{path.lstrip('/')}"
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------ #
    # Market data (Gamma API - no auth required)
    # ------------------------------------------------------------------ #

    def get_markets(
        self,
        query_string: str = "",
        limit: int = 100,
        offset: int = 0,
        active: bool = True,
        closed: bool = False,
    ) -> list[dict]:
        """Search for prediction markets by keyword."""
        params: dict = {
            "limit": limit,
            "offset": offset,
            "active": str(active).lower(),
            "closed": str(closed).lower(),
        }
        if query_string:
            params["_c"] = query_string  # full-text search field
        data = self._gamma_get("markets", params)
        # Gamma returns either a list or {"markets": [...]}
        if isinstance(data, list):
            return data
        return data.get("markets", [])

    def get_market(self, condition_id: str) -> dict:
        """Fetch a single market by its condition ID."""
        return self._gamma_get(f"markets/{condition_id}")

    def get_market_orderbook(self, token_id: str) -> dict:
        """Fetch the current orderbook for a token."""
        client = self._clob()
        return client.get_order_book(token_id)

    def get_midpoint(self, token_id: str) -> float | None:
        """Return the mid-market price (0-1) for a YES token.

        Tries the authenticated CLOB endpoint first; falls back to the public
        Gamma prices endpoint (no wallet required, useful for paper trading).
        """
        # --- Gamma public fallback (always tried first in dry-run / no-key mode) ---
        try:
            resp = self._gamma_get(f"prices", params={"token_id": token_id})
            # Gamma returns {"price": "0.62"} or similar
            price_str = resp.get("price") or resp.get("midpoint")
            if price_str is not None:
                return float(price_str)
        except Exception:
            pass  # fall through to CLOB

        # --- CLOB authenticated endpoint ---
        try:
            client = self._clob()
            resp = client.get_midpoint(token_id)
            return float(resp.get("mid", 0))
        except Exception as exc:
            logger.warning("Could not fetch midpoint for %s: %s", token_id, exc)
            return None

    # ------------------------------------------------------------------ #
    # Account info
    # ------------------------------------------------------------------ #

    def get_balance(self) -> float:
        """Return the USDC balance of the trading wallet.

        Returns a paper-trading sentinel value (10 000 USDC) when the
        private key is the dry-run dummy, so position-size checks still pass.
        """
        _DUMMY_KEY = "0x0000000000000000000000000000000000000000000000000000000000000001"
        if self._private_key == _DUMMY_KEY:
            logger.info("Dry-run mode: reporting paper balance of 10 000 USDC.")
            return 10_000.0
        try:
            client = self._clob()
            balance_info = client.get_balance_allowance(
                params={"asset_type": "COLLATERAL"}
            )
            return float(balance_info.get("balance", 0)) / 1e6  # USDC has 6 decimals
        except Exception as exc:
            logger.error("Failed to fetch balance: %s", exc)
            return 0.0

    # ------------------------------------------------------------------ #
    # Order placement (CLOB API - requires auth)
    # ------------------------------------------------------------------ #

    def place_market_order(
        self,
        token_id: str,
        side: str,  # "BUY" or "SELL"
        amount_usdc: float,
    ) -> dict:
        """Place a market order for ``amount_usdc`` USDC worth of the token.

        ``side`` should be ``"BUY"`` to bet YES, ``"SELL"`` to bet NO.
        Returns the raw API response dict.
        """
        from py_clob_client.clob_types import MarketOrderArgs, OrderType

        client = self._clob()
        args = MarketOrderArgs(
            token_id=token_id,
            amount=amount_usdc,
        )
        signed_order = client.create_market_order(args)
        response = client.post_order(signed_order, OrderType.FOK)
        logger.info(
            "Market order placed: side=%s token=%s amount=%.2f USDC -> %s",
            side,
            token_id,
            amount_usdc,
            response,
        )
        return response

    def place_limit_order(
        self,
        token_id: str,
        side: str,  # "BUY" or "SELL"
        price: float,  # 0-1
        size_usdc: float,
    ) -> dict:
        """Place a GTC limit order.

        ``price`` is the token price in USDC (0-1 range).
        ``size_usdc`` is the notional amount in USDC.
        """
        from py_clob_client.clob_types import LimitOrderArgs, OrderType, Side

        clob_side = Side.BUY if side.upper() == "BUY" else Side.SELL

        client = self._clob()
        args = LimitOrderArgs(
            token_id=token_id,
            side=clob_side,
            price=price,
            size=size_usdc / price,  # size is in outcome tokens, not USDC
        )
        signed_order = client.create_order(args)
        response = client.post_order(signed_order, OrderType.GTC)
        logger.info(
            "Limit order placed: side=%s token=%s price=%.4f size=%.2f USDC -> %s",
            side,
            token_id,
            price,
            size_usdc,
            response,
        )
        return response
