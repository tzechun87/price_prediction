"""Kalshi connector.

Reads use the public `/markets` and `/markets/{ticker}/orderbook` endpoints
(no auth required). Order placement (`POST /portfolio/orders`) requires an
API key pair: generate one under Account & security -> API Keys in the Kalshi
UI, then set KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH.

Every authenticated request is signed per Kalshi's documented scheme:
sign `timestamp_ms + METHOD + path` with RSA-PSS/SHA-256 using the account's
private key, and send the result as KALSHI-ACCESS-SIGNATURE alongside
KALSHI-ACCESS-KEY and KALSHI-ACCESS-TIMESTAMP. Verify this against
docs.kalshi.com before relying on it for live trading -- signing schemes on
regulated-exchange APIs do change.
"""

from __future__ import annotations

import base64
import time
from typing import Any
from urllib.parse import urlparse

import requests

from prob_engine.config import Settings
from prob_engine.connectors.base import ConnectorError, MarketConnector
from prob_engine.models import Market, Outcome, OrderRequest, OrderResult, Side, Venue

_REQUEST_TIMEOUT = 10


class KalshiConnector(MarketConnector):
    venue_name = "kalshi"

    def __init__(self, settings: Settings | None = None, session: requests.Session | None = None):
        self.settings = settings or Settings.from_env()
        self.session = session or requests.Session()
        self._private_key = None

    def list_markets(self, query: str | None = None, limit: int = 50) -> list[Market]:
        params: dict[str, Any] = {"limit": limit, "status": "open"}
        if query:
            params["ticker"] = query
        data = self._request("GET", "/markets", params=params)
        return [self._parse_market(raw) for raw in data.get("markets", [])]

    def get_market(self, market_id: str) -> Market:
        data = self._request("GET", f"/markets/{market_id}")
        raw = data.get("market")
        if not raw:
            raise ConnectorError(f"kalshi market {market_id!r} not found")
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
                message="dry_run: no order sent to Kalshi",
            )

        if not (self.settings.kalshi_api_key_id and self.settings.kalshi_private_key_path):
            raise ConnectorError(
                "KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH must be set to place "
                "live Kalshi orders"
            )

        price_cents = round(order.limit_price * 100)
        count = max(1, round(order.size_usd / order.limit_price))
        body = {
            "ticker": order.market_id,
            "action": "buy",
            "side": order.side.value,
            "count": count,
            "type": "limit",
            f"{order.side.value}_price": price_cents,
        }
        resp = self._request("POST", "/portfolio/orders", json_body=body, authed=True)
        placed = resp.get("order", {})
        return OrderResult(
            request=order,
            dry_run=False,
            accepted=placed.get("status") not in ("rejected", "canceled"),
            venue_order_id=placed.get("order_id"),
            filled_size_usd=count * order.limit_price,
            avg_price=order.limit_price,
            message=str(placed) or str(resp),
        )

    def _load_private_key(self):
        if self._private_key is not None:
            return self._private_key
        from cryptography.hazmat.primitives import serialization

        with open(self.settings.kalshi_private_key_path, "rb") as f:
            self._private_key = serialization.load_pem_private_key(f.read(), password=None)
        return self._private_key

    def _sign(self, method: str, path: str) -> dict[str, str]:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        timestamp_ms = str(int(time.time() * 1000))
        message = f"{timestamp_ms}{method}{path}".encode()
        signature = self._load_private_key().sign(
            message,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256().digest_size),
            hashes.SHA256(),
        )
        return {
            "KALSHI-ACCESS-KEY": self.settings.kalshi_api_key_id,
            "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        }

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        authed: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.settings.kalshi_base_url}{path}"
        headers = {"Content-Type": "application/json"}
        if authed:
            full_path = urlparse(url).path  # includes /trade-api/v2 prefix
            headers.update(self._sign(method, full_path))
        try:
            resp = self.session.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=headers,
                timeout=_REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ConnectorError(f"kalshi request to {url} failed: {exc}") from exc
        return resp.json()

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market:
        yes_ask = raw.get("yes_ask")
        no_ask = raw.get("no_ask")
        yes_bid = raw.get("yes_bid")
        no_bid = raw.get("no_bid")
        outcomes = [
            Outcome(
                outcome_id=f"{raw['ticker']}:yes",
                label="Yes",
                side=Side.YES,
                ask_price=(yes_ask or 0) / 100,
                bid_price=(yes_bid / 100) if yes_bid is not None else None,
            ),
            Outcome(
                outcome_id=f"{raw['ticker']}:no",
                label="No",
                side=Side.NO,
                ask_price=(no_ask or 0) / 100,
                bid_price=(no_bid / 100) if no_bid is not None else None,
            ),
        ]
        return Market(
            venue=Venue.KALSHI,
            market_id=str(raw["ticker"]),
            title=str(raw.get("title", raw.get("subtitle", ""))),
            outcomes=outcomes,
            taker_fee_bps=0.0,  # Kalshi fees are a schedule, not a flat bps; see docs
            close_time=_parse_close_time(raw.get("close_time")),
        )


def _parse_close_time(value: Any) -> float | None:
    if not value:
        return None
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
