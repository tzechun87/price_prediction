"""Environment-driven configuration. No secrets are hardcoded or logged."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    # --- Polymarket ---
    polymarket_gamma_url: str = "https://gamma-api.polymarket.com"
    polymarket_clob_url: str = "https://clob.polymarket.com"
    polymarket_private_key: str | None = None
    polymarket_chain_id: int = 137

    # --- Kalshi ---
    kalshi_base_url: str = "https://api.kalshi.com/trade-api/v2"
    kalshi_api_key_id: str | None = None
    kalshi_private_key_path: str | None = None

    # --- World.xyz ---
    worldxyz_base_url: str = "https://api.world.xyz"
    worldxyz_api_key: str | None = None

    # --- Selector / execution ---
    min_edge: float = 0.03
    max_kelly_fraction: float = 0.25
    max_position_usd: float = 100.0
    dry_run: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            polymarket_gamma_url=os.environ.get(
                "POLYMARKET_GAMMA_URL", cls.polymarket_gamma_url
            ),
            polymarket_clob_url=os.environ.get(
                "POLYMARKET_CLOB_URL", cls.polymarket_clob_url
            ),
            polymarket_private_key=os.environ.get("POLYMARKET_PRIVATE_KEY"),
            polymarket_chain_id=int(
                os.environ.get("POLYMARKET_CHAIN_ID", cls.polymarket_chain_id)
            ),
            kalshi_base_url=os.environ.get("KALSHI_BASE_URL", cls.kalshi_base_url),
            kalshi_api_key_id=os.environ.get("KALSHI_API_KEY_ID"),
            kalshi_private_key_path=os.environ.get("KALSHI_PRIVATE_KEY_PATH"),
            worldxyz_base_url=os.environ.get(
                "WORLDXYZ_BASE_URL", cls.worldxyz_base_url
            ),
            worldxyz_api_key=os.environ.get("WORLDXYZ_API_KEY"),
            min_edge=_float_env("PROB_ENGINE_MIN_EDGE", cls.min_edge),
            max_kelly_fraction=_float_env(
                "PROB_ENGINE_MAX_KELLY_FRACTION", cls.max_kelly_fraction
            ),
            max_position_usd=_float_env(
                "PROB_ENGINE_MAX_POSITION_USD", cls.max_position_usd
            ),
            # Live trading requires an explicit, affirmative opt-out of dry-run.
            dry_run=os.environ.get("PROB_ENGINE_DRY_RUN", "true").lower()
            not in ("false", "0", "no"),
        )
