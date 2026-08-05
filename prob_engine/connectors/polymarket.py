"""Polymarket connector.

Reads use the public Gamma API (https://docs.polymarket.com/) which requires no
auth. Order placement uses `py_clob_client_v2` (CLOB v2, live since April 2026);
that package and a funded wallet private key are only required if you actually
call `place_order` with `dry_run=False`.
"""

from __future__ import annotations

import json
from typing import Any

import requests

from prob_engine.config import Settings
from prob_engine.connectors.base import ConnectorError, MarketConnector
from prob_engine.models import Market, Outcome, OrderRequest, OrderResult, Side, Venue

_REQUEST_TIMEOUT = 10


class PolymarketConnector(MarketConnector):
    venue_name = "polymarket"

    def __init__(self, settings: Settings | None = None, session: requests.Session | None = None):
        self.settings = settings or Settings.from_env()
        self.session = session or requests.Session()
        self._clob_client = None  # lazily built, only needed for live orders

    def list_markets(self, query: str | None = None, limit: int = 50) -> list[Market]:
        params: dict[str, Any] = {"active": "true", "closed": "false", "limit": limit}
        if query:
            params["search"] = query
        data = self._get(f"{self.settings.polymarket_gamma_url}/markets", params)
        return [m for raw in data if (m := self._parse_market(raw)) is not None]

    def get_market(self, market_id: str) -> Market:
        data = self._get(
            f"{self.settings.polymarket_gamma_url}/markets", {"id": market_id}
        )
        if not data:
            raise ConnectorError(f"polymarket market {market_id!r} not found")
        market = self._parse_market(data[0])
        if market is None:
            raise ConnectorError(f"polymarket market {market_id!r} is not a binary market")
        return market

    def place_order(self, order: OrderRequest, dry_run: bool = True) -> OrderResult:
        if dry_run:
            return OrderResult(
                request=order,
                dry_run=True,
                accepted=True,
                venue_order_id=None,
                filled_size_usd=order.size_usd,
                avg_price=order.limit_price,
                message="dry_run: no order sent to Polymarket CLOB",
            )

        if not self.settings.polymarket_private_key:
            raise ConnectorError(
                "POLYMARKET_PRIVATE_KEY is not set; refusing to place a live order"
            )

        client = self._get_clob_client()
        try:
            from py_clob_client_v2.clob_types import OrderArgs, PartialCreateOrderOptions
            from py_clob_client_v2.order_builder.constants import BUY, SELL
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise ConnectorError(
                "py_clob_client_v2 is required for live Polymarket orders "
                "(pip install py_clob_client_v2)"
            ) from exc

        side = BUY if order.side == Side.YES else SELL
        args = OrderArgs(
            token_id=order.outcome_id,
            price=order.limit_price,
            side=side,
            size=order.size_usd / order.limit_price,
        )
        try:
            resp = client.create_and_post_order(
                order_args=args,
                options=PartialCreateOrderOptions(tick_size="0.01"),
            )
        except Exception as exc:  # noqa: BLE001 - surface any SDK error uniformly
            raise ConnectorError(f"polymarket order failed: {exc}") from exc

        return OrderResult(
            request=order,
            dry_run=False,
            accepted=bool(resp.get("success", True)),
            venue_order_id=resp.get("orderID") or resp.get("orderId"),
            filled_size_usd=order.size_usd,
            avg_price=order.limit_price,
            message=str(resp),
        )

    def _get_clob_client(self):
        if self._clob_client is not None:
            return self._clob_client
        try:
            from py_clob_client_v2.client import ClobClient
        except ImportError as exc:
            raise ConnectorError(
                "py_clob_client_v2 is required for live Polymarket orders "
                "(pip install py_clob_client_v2)"
            ) from exc
        client = ClobClient(
            host=self.settings.polymarket_clob_url,
            chain_id=self.settings.polymarket_chain_id,
            key=self.settings.polymarket_private_key,
        )
        creds = client.create_or_derive_api_key()
        self._clob_client = ClobClient(
            host=self.settings.polymarket_clob_url,
            chain_id=self.settings.polymarket_chain_id,
            key=self.settings.polymarket_private_key,
            creds=creds,
        )
        return self._clob_client

    def _get(self, url: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            resp = self.session.get(url, params=params, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ConnectorError(f"polymarket request to {url} failed: {exc}") from exc
        data = resp.json()
        return data if isinstance(data, list) else data.get("data", [])

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market | None:
        token_ids = _json_list(raw.get("clobTokenIds"))
        prices = _json_list(raw.get("outcomePrices"))
        outcome_names = _json_list(raw.get("outcomes")) or ["Yes", "No"]
        if len(token_ids) != 2 or len(prices) != 2:
            return None  # not a simple binary market; skip for now

        outcomes = []
        for token_id, price, name in zip(token_ids, prices, outcome_names):
            side = Side.YES if str(name).lower().startswith("y") else Side.NO
            outcomes.append(
                Outcome(
                    outcome_id=str(token_id),
                    label=str(name),
                    side=side,
                    ask_price=float(price),
                )
            )

        return Market(
            venue=Venue.POLYMARKET,
            market_id=str(raw.get("conditionId") or raw.get("id")),
            title=str(raw.get("question", "")),
            outcomes=outcomes,
            taker_fee_bps=float(raw.get("makerBaseFee", 0) or 0),
            close_time=_parse_iso(raw.get("endDate")),
        )


def _json_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _parse_iso(value: Any) -> float | None:
    if not value:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
