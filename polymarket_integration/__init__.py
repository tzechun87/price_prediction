"""
Polymarket integration for ETH price prediction trading.

Uses LSTM/GRU model predictions to place bets on Polymarket ETH price markets.
"""

from .config import Config
from .client import PolymarketClient
from .markets import MarketFinder
from .predictor import ETHPredictor
from .trader import Trader

__all__ = ["Config", "PolymarketClient", "MarketFinder", "ETHPredictor", "Trader"]
