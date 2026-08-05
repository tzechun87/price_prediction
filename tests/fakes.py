"""Shared network-free test doubles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


class FakeResponse:
    def __init__(self, json_data: Any, status_code: int = 200):
        self._json_data = json_data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"status {self.status_code}")

    def json(self) -> Any:
        return self._json_data


@dataclass
class FakeSession:
    """Stands in for requests.Session; `handler` decides the response per call."""

    handler: Callable[..., FakeResponse]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def get(self, url, params=None, timeout=None, headers=None):
        return self.request("GET", url, params=params, timeout=timeout, headers=headers)

    def request(self, method, url, params=None, json=None, headers=None, timeout=None):
        self.calls.append(
            {"method": method, "url": url, "params": params, "json": json, "headers": headers}
        )
        return self.handler(method=method, url=url, params=params, json=json, headers=headers)
