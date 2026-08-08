"""Minimal Polymarket API client with geoblock detection and proxy fallback.

Polymarket restricts access from certain jurisdictions (e.g. the United
States). Blocked requests typically come back as an HTTP 403/451, or as an
HTTP 200 whose body is a CloudFront/WAF block page instead of JSON. This
module wraps the public Gamma API and CLOB API and turns those symptoms into
a single, explicit ``PolymarketGeoblockedError`` instead of letting callers
fail on a confusing JSON-decode error.

If a proxy is configured (either explicitly or via the ``POLYMARKET_PROXY``
environment variable), a geoblocked request is retried once through that
proxy before giving up.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import requests

GAMMA_API_BASE = "https://gamma-api.polymarket.com"
CLOB_API_BASE = "https://clob.polymarket.com"

DEFAULT_TIMEOUT = 10

# Substrings that show up in Polymarket / CloudFront geoblock responses.
_GEOBLOCK_MARKERS = (
    "restricted jurisdiction",
    "restricted territory",
    "restricted location",
    "not available in your",
    "not available in your region",
    "geo-blocked",
    "geoblocked",
    "geo blocked",
    "access denied",
)

_GEOBLOCK_STATUS_CODES = (403, 451)


class PolymarketError(Exception):
    """Base error for Polymarket client failures."""


class PolymarketGeoblockedError(PolymarketError):
    """Raised when Polymarket appears to be blocking the request by geography."""

    def __init__(self, url: str, status_code: Optional[int] = None):
        self.url = url
        self.status_code = status_code
        message = (
            f"Polymarket request to {url} was geoblocked "
            f"(status={status_code}). Polymarket restricts access from "
            "certain jurisdictions (including the United States). Set the "
            "POLYMARKET_PROXY environment variable to a proxy URL located "
            "in a supported region, or pass proxy=... to PolymarketClient, "
            "to work around this."
        )
        super().__init__(message)


def _looks_geoblocked(response: requests.Response) -> bool:
    if response.status_code in _GEOBLOCK_STATUS_CODES:
        return True

    content_type = response.headers.get("Content-Type", "")
    if "application/json" not in content_type:
        # Polymarket's APIs always return JSON on success. A non-JSON body
        # (usually an HTML CloudFront/WAF page) on a 200 is a strong signal
        # of a geo/WAF block rather than a real API response.
        body = response.text.lower()
        if any(marker in body for marker in _GEOBLOCK_MARKERS):
            return True
        if "<html" in body and response.status_code != 200:
            return True

    return False


class PolymarketClient:
    """Small client for Polymarket's public Gamma and CLOB REST APIs.

    Parameters
    ----------
    gamma_base_url:
        Base URL for the Gamma API (market metadata, events).
    clob_base_url:
        Base URL for the CLOB API (order book, prices).
    proxy:
        Optional proxy URL (e.g. ``"http://user:pass@host:port"``) used as a
        fallback when a direct request is geoblocked. Defaults to the
        ``POLYMARKET_PROXY`` environment variable if set.
    session:
        Optional ``requests.Session`` to reuse connections; a new one is
        created if not provided.
    timeout:
        Per-request timeout in seconds.
    """

    def __init__(
        self,
        gamma_base_url: str = GAMMA_API_BASE,
        clob_base_url: str = CLOB_API_BASE,
        proxy: Optional[str] = None,
        session: Optional[requests.Session] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.gamma_base_url = gamma_base_url.rstrip("/")
        self.clob_base_url = clob_base_url.rstrip("/")
        self.proxy = proxy or os.environ.get("POLYMARKET_PROXY")
        self.session = session or requests.Session()
        self.timeout = timeout

    def _get(self, url: str, params: Optional[dict] = None) -> Any:
        response = self.session.get(url, params=params, timeout=self.timeout)

        if _looks_geoblocked(response):
            if self.proxy:
                proxied = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                    proxies={"https": self.proxy, "http": self.proxy},
                )
                if not _looks_geoblocked(proxied):
                    proxied.raise_for_status()
                    return proxied.json()
            raise PolymarketGeoblockedError(url, response.status_code)

        response.raise_for_status()
        return response.json()

    def get_markets(self, limit: int = 20, active: bool = True, **params: Any) -> Any:
        """List markets from the Gamma API."""
        params.update({"limit": limit, "active": str(active).lower()})
        return self._get(f"{self.gamma_base_url}/markets", params=params)

    def get_market(self, slug: str) -> Any:
        """Fetch a single market by its slug."""
        return self._get(f"{self.gamma_base_url}/markets", params={"slug": slug})

    def get_price_history(self, token_id: str, interval: str = "1d") -> Any:
        """Fetch CLOB price history for an outcome token."""
        return self._get(
            f"{self.clob_base_url}/prices-history",
            params={"market": token_id, "interval": interval},
        )
