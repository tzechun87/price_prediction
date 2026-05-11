"""
ETH price predictor using the trained LSTM/GRU model.

Loads the best saved model from the artifacts directory, fetches recent
ETH-USD OHLCV data, engineers the same features used during training,
and returns a next-day price prediction along with the current price.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Prediction:
    """Result returned by ETHPredictor.predict()."""

    current_price: float
    predicted_price: float
    predicted_change_pct: float  # (predicted - current) / current
    model_name: str              # "lstm" or "gru"

    @property
    def direction(self) -> str:
        return "UP" if self.predicted_change_pct > 0 else "DOWN"

    def __str__(self) -> str:
        return (
            f"[{self.model_name.upper()}] Current ETH: ${self.current_price:,.2f} | "
            f"Predicted: ${self.predicted_price:,.2f} | "
            f"Change: {self.predicted_change_pct:+.2%} ({self.direction})"
        )


class ETHPredictor:
    """Loads the trained model artefacts and generates next-day ETH price predictions."""

    def __init__(
        self,
        artifacts_dir: str = "./artifacts",
        eth_ticker: str = "ETH-USD",
        lookback_days: int = 120,
        sequence_length: int = 60,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.eth_ticker = eth_ticker
        self.lookback_days = lookback_days
        self.sequence_length = sequence_length

        self._model = None
        self._scaler_features = None
        self._scaler_target = None
        self._model_name: str = "unknown"

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def predict(self) -> Prediction:
        """Fetch recent data, run inference, return a Prediction.

        If no trained model is found in ``artifacts_dir`` a simple EMA
        trend signal is used instead (suitable for paper-trading / demos).
        """
        df = self._fetch_and_engineer_features()
        current_price = float(df["Close"].iloc[-1])

        try:
            self._ensure_model_loaded()
            sequence = self._build_sequence(df)
            predicted_price = self._run_inference(sequence)
            model_name = self._model_name
        except FileNotFoundError:
            logger.warning(
                "No trained model found -- using EMA trend fallback predictor. "
                "Run ETH_Price_Prediction_LSTM_GRU.ipynb to train a real model."
            )
            predicted_price = self._predict_ema_trend(df)
            model_name = "ema_trend_fallback"

        change_pct = (predicted_price - current_price) / current_price

        return Prediction(
            current_price=current_price,
            predicted_price=predicted_price,
            predicted_change_pct=change_pct,
            model_name=model_name,
        )

    def _predict_ema_trend(self, df) -> float:
        """Simple next-day price estimate based on EMA-12 / EMA-26 momentum."""
        close = df["Close"]
        ema_short = close.ewm(span=12, adjust=False).mean().iloc[-1]
        ema_long = close.ewm(span=26, adjust=False).mean().iloc[-1]
        current = float(close.iloc[-1])

        momentum = (ema_short - ema_long) / ema_long
        predicted = current * (1.0 + momentum * 0.5)
        return float(predicted)

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return

        import joblib

        # Prefer the GRU model if both are available (slightly better on avg)
        for name in ("gru", "lstm"):
            model_path = self.artifacts_dir / f"best_{name}_model.keras"
            if not model_path.exists():
                model_path = self.artifacts_dir / f"best_{name}_model.h5"
            if model_path.exists():
                from tensorflow import keras

                self._model = keras.models.load_model(str(model_path))
                self._model_name = name
                logger.info("Loaded %s model from %s", name.upper(), model_path)
                break

        if self._model is None:
            raise FileNotFoundError(
                f"No trained model found in {self.artifacts_dir}. "
                "Run the ETH_Price_Prediction_LSTM_GRU.ipynb notebook first."
            )

        # Load scalers
        feat_scaler_path = self.artifacts_dir / "feature_scaler.pkl"
        tgt_scaler_path = self.artifacts_dir / "target_scaler.pkl"

        if feat_scaler_path.exists():
            self._scaler_features = joblib.load(feat_scaler_path)
            logger.info("Loaded feature scaler from %s", feat_scaler_path)
        else:
            logger.warning(
                "Feature scaler not found at %s; predictions may be inaccurate.",
                feat_scaler_path,
            )

        if tgt_scaler_path.exists():
            self._scaler_target = joblib.load(tgt_scaler_path)
            logger.info("Loaded target scaler from %s", tgt_scaler_path)
        else:
            logger.warning(
                "Target scaler not found at %s; raw model output will be used.",
                tgt_scaler_path,
            )

    # ------------------------------------------------------------------ #
    # Feature engineering  (mirrors the notebook logic)
    # ------------------------------------------------------------------ #

    def _fetch_and_engineer_features(self):
        """Download recent ETH data and compute the same 16+ technical features
        that were used during model training."""
        import pandas as pd
        import yfinance as yf

        # Download a bit more than needed to avoid NaN at the edges
        download_days = self.lookback_days + 30
        df = yf.download(
            self.eth_ticker,
            period=f"{download_days}d",
            interval="1d",
            progress=False,
        )

        if df.empty:
            raise RuntimeError(
                f"Could not download data for {self.eth_ticker}. "
                "Check your internet connection."
            )

        # Flatten multi-level columns if present (yfinance >= 0.2)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.dropna(inplace=True)

        df = self._add_technical_indicators(df)
        df.dropna(inplace=True)

        return df

    @staticmethod
    def _add_technical_indicators(df):
        """Compute the technical indicators used by the notebook."""
        import pandas as pd

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        # --- Returns ---
        df["returns"] = close.pct_change()
        df["log_returns"] = np.log(close / close.shift(1))

        # --- Moving averages ---
        df["ma_7"] = close.rolling(7).mean()
        df["ma_21"] = close.rolling(21).mean()
        df["ma_50"] = close.rolling(50).mean()

        # --- RSI (14-period) ---
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))

        # --- Stochastic RSI ---
        rsi = df["rsi"]
        rsi_min = rsi.rolling(14).min()
        rsi_max = rsi.rolling(14).max()
        df["stoch_rsi"] = (rsi - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan)

        # --- MACD ---
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        df["macd"] = macd
        df["macd_signal"] = signal
        df["macd_hist"] = macd - signal

        # --- Bollinger Bands ---
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        df["bb_upper"] = bb_mid + 2 * bb_std
        df["bb_lower"] = bb_mid - 2 * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mid

        # --- CCI ---
        typical = (high + low + close) / 3
        cci_mean = typical.rolling(20).mean()
        cci_mad = typical.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())))
        df["cci"] = (typical - cci_mean) / (0.015 * cci_mad)

        # --- Volume ---
        df["volume_ma"] = volume.rolling(20).mean()
        df["volume_ratio"] = volume / df["volume_ma"]

        return df

    # ------------------------------------------------------------------ #
    # Sequence building & inference
    # ------------------------------------------------------------------ #

    def _build_sequence(self, df) -> np.ndarray:
        """Build the (1, sequence_length, n_features) input tensor."""
        # Feature columns (same order as notebook)
        feature_cols = [
            "Open", "High", "Low", "Close", "Volume",
            "returns", "log_returns",
            "ma_7", "ma_21", "ma_50",
            "rsi", "stoch_rsi",
            "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_lower", "bb_width",
            "cci",
            "volume_ma", "volume_ratio",
        ]
        # Only keep columns that actually exist in df
        feature_cols = [c for c in feature_cols if c in df.columns]

        data = df[feature_cols].values
        tail = data[-self.sequence_length :]

        if self._scaler_features is not None:
            tail = self._scaler_features.transform(tail)

        return tail[np.newaxis, :, :]  # shape: (1, seq_len, n_features)

    def _run_inference(self, sequence: np.ndarray) -> float:
        """Run the model and inverse-transform the output."""
        raw_pred = self._model.predict(sequence, verbose=0)  # shape: (1, 1) or (1,)
        raw_value = float(raw_pred.flatten()[0])

        if self._scaler_target is not None:
            predicted = self._scaler_target.inverse_transform([[raw_value]])[0][0]
        else:
            predicted = raw_value

        return float(predicted)
