"""
Configuration management for the Polymarket integration.

All settings are loaded from environment variables (or a .env file).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # Polymarket / wallet credentials
    # ------------------------------------------------------------------ #
    # Ethereum private key (hex, with or without 0x prefix) used to sign
    # L1 auth and derive the Polymarket CLOB API keys on first run.
    private_key: str = field(default_factory=lambda: _require("POLYMARKET_PRIVATE_KEY"))

    # Polygon (MATIC) RPC endpoint.  Public endpoint used as default.
    polygon_rpc: str = field(
        default_factory=lambda: os.getenv(
            "POLYGON_RPC_URL", "https://polygon-rpc.com"
        )
    )

    # Polymarket CLOB API base URL
    clob_host: str = field(
        default_factory=lambda: os.getenv(
            "POLYMARKET_CLOB_HOST", "https://clob.polymarket.com"
        )
    )

    # Polymarket Gamma (market data) API base URL
    gamma_host: str = field(
        default_factory=lambda: os.getenv(
            "POLYMARKET_GAMMA_HOST", "https://gamma-api.polymarket.com"
        )
    )

    # Chain ID: 137 = Polygon mainnet, 80002 = Amoy testnet
    chain_id: int = field(
        default_factory=lambda: int(os.getenv("POLYMARKET_CHAIN_ID", "137"))
    )

    # ------------------------------------------------------------------ #
    # Model / prediction settings
    # ------------------------------------------------------------------ #
    # Directory where trained model artefacts are saved by the notebook
    artifacts_dir: str = field(
        default_factory=lambda: os.getenv("ARTIFACTS_DIR", "./artifacts")
    )

    # Ticker symbol used when fetching historical ETH data (yfinance)
    eth_ticker: str = field(
        default_factory=lambda: os.getenv("ETH_TICKER", "ETH-USD")
    )

    # Number of past days of ETH data to fetch for feature engineering
    lookback_days: int = field(
        default_factory=lambda: int(os.getenv("LOOKBACK_DAYS", "120"))
    )

    # Sequence length the model was trained with (must match notebook default)
    sequence_length: int = field(
        default_factory=lambda: int(os.getenv("SEQUENCE_LENGTH", "60"))
    )

    # ------------------------------------------------------------------ #
    # Trading / risk settings
    # ------------------------------------------------------------------ #
    # Maximum USDC to spend on a single trade
    max_trade_usdc: float = field(
        default_factory=lambda: float(os.getenv("MAX_TRADE_USDC", "10.0"))
    )

    # Minimum predicted price-change percentage before placing any bet.
    # E.g. 0.01 means the model must predict >=1% move to trigger a trade.
    min_move_threshold: float = field(
        default_factory=lambda: float(os.getenv("MIN_MOVE_THRESHOLD", "0.01"))
    )

    # Maximum token price to pay (0-1 range).  Avoids buying near-certain
    # outcomes where the upside is tiny.
    max_token_price: float = field(
        default_factory=lambda: float(os.getenv("MAX_TOKEN_PRICE", "0.85"))
    )

    # Minimum token price to pay.  Avoids extremely long-shot bets.
    min_token_price: float = field(
        default_factory=lambda: float(os.getenv("MIN_TOKEN_PRICE", "0.10"))
    )

    # Dry-run mode: log intended trades without submitting orders
    dry_run: bool = field(
        default_factory=lambda: os.getenv("DRY_RUN", "true").lower() == "true"
    )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables.

        Call ``load_dotenv()`` before this if you use a .env file.
        """
        return cls()


def _require(var: str) -> str:
    value = os.getenv(var)
    if not value:
        # In dry-run mode a real private key is not needed (no orders are signed).
        if os.getenv("DRY_RUN", "true").lower() == "true":
            return "0x0000000000000000000000000000000000000000000000000000000000000001"
        raise EnvironmentError(
            f"Required environment variable '{var}' is not set. "
            "Copy .env.example to .env and fill in the values."
        )
    return value
