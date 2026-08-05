"""World.xyz connector.

World.xyz is a Solana-based prediction market (YES/NO outcome tokens settling
against a USD-pegged stablecoin) that launched in mid-2026. As of writing it
has no publicly published REST API reference, so this client targets a
conventional REST shape consistent with how the other two connectors work:

    GET  {base_url}/v1/markets            -> list open markets
    GET  {base_url}/v1/markets/{id}       -> single market + current quotes
    POST {base_url}/v1/orders             -> place an order (Bearer auth)

Set WORLDXYZ_BASE_URL and WORLDXYZ_API_KEY once you have real credentials and
confirmed endpoint paths/response shapes from World.xyz; update `_parse_market`
below to match their actual JSON schema. Until then, treat `list_markets` and
`get_market` as best-effort and verify responses before trusting them, and
`place_order` will refuse to run live (raising ConnectorError) unless
WORLDXYZ_API_KEY is set.
"""

from __future__ import annotations

from typing import Any

import requests

from prob_engine.config import Settings
from prob_engine.connectors.base import ConnectorError, MarketConnector
from prob_engine.models import Market, Outcome, OrderRequest, OrderResult, Side, Venue

_REQUEST_TIMEOUT = 10


class WorldXyzConnector(MarketConnector):
    venue_name = "worldxyz"

    def __init__(self, settings: Settings | None = None, session: requests.Session | None = None):
        self.settings = settings or Settings.from_env()
        self.session = session or requests.Session()

    def list_markets(self, query: str | None = None, limit: int = 50) -> list[Market]:
        params: dict[str, Any] = {"limit": limit}
        if query:
            params["q"] = query
        data = self._request("GET", "/v1/markets", params=params)
        return [self._parse_market(raw) for raw in data.get("markets", [])]

    def get_market(self, market_id: str) -> Market:
        data = self._request("GET", f"/v1/markets/{market_id}")
        raw = data.get("market", data)
        if not raw:
            raise ConnectorError(f"worldxyz market {market_id!r} not found")
        return self._parse_market(raw)

    def place_order(self, order: OrderRequest, dry_run: bool = True) -> OrderResult:
        if dry_run:
            return OrderResult(
                request=order,
                dry_run=True,
                accepted=True,
                venue_order_id=None,
                filled_size_usd=order.size_usd,
                avg_price=order.limit_price,
                message="dry_run: no order sent to World.xyz",
            )

        if not self.settings.worldxyz_api_key:
            raise ConnectorError(
                "WORLDXYZ_API_KEY is not set; refusing to place a live order"
            )

        body = {
            "market_id": order.market_id,
            "outcome_id": order.outcome_id,
            "side": "buy",
            "outcome_side": order.side.value,
            "limit_price": order.limit_price,
            "size_usd": order.size_usd,
        }
        resp = self._request("POST", "/v1/orders", json_body=body, authed=True)
        return OrderResult(
            request=order,
            dry_run=False,
            accepted=bool(resp.get("accepted", resp.get("status") == "open")),
            venue_order_id=resp.get("order_id"),
            filled_size_usd=resp.get("filled_size_usd", order.size_usd),
            avg_price=resp.get("avg_price", order.limit_price),
            message=str(resp),
        )

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        authed: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.settings.worldxyz_base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if authed:
            headers["Authorization"] = f"Bearer {self.settings.worldxyz_api_key}"
        try:
            resp = self.session.request(
                method, url, params=params, json=json_body, headers=headers,
                timeout=_REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ConnectorError(f"worldxyz request to {url} failed: {exc}") from exc
        return resp.json()

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market:
        outcomes = []
        for o in raw.get("outcomes", []):
            side = Side.YES if str(o.get("label", "")).lower().startswith("y") else Side.NO
            outcomes.append(
                Outcome(
                    outcome_id=str(o.get("id")),
                    label=str(o.get("label", "")),
                    side=side,
                    ask_price=float(o.get("ask_price", o.get("price", 0))),
                    bid_price=(
                        float(o["bid_price"]) if o.get("bid_price") is not None else None
                    ),
                )
            )
        return Market(
            venue=Venue.WORLDXYZ,
            market_id=str(raw.get("id")),
            title=str(raw.get("title", raw.get("question", ""))),
            outcomes=outcomes,
            taker_fee_bps=float(raw.get("taker_fee_bps", 0) or 0),
            close_time=raw.get("close_time"),
        )
