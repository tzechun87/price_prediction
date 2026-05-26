"""
Walk-forward backtest of the EMA-trend predictor against historical ETH-USD data.

Simulates daily Polymarket-style binary bets: each day the predictor votes UP or
DOWN, and we "buy YES" or "buy NO" at the configured token price (odds).  The bet
resolves the next trading day based on whether ETH actually closed higher.

Usage:
    python3 backtest.py                          # 365-day backtest, $10 stake, 50¢ odds
    python3 backtest.py --days 730 --stake 25    # 2-year backtest, larger stake
    python3 backtest.py --odds 0.55              # bet into slightly unfavourable odds
    python3 backtest.py --csv trades.csv         # dump trade log to CSV
    python3 backtest.py --threshold 0.005        # only trade when move > 0.5%

Dependencies: yfinance, pandas, numpy  (pip install yfinance pandas numpy)
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

from polymarket_integration.predictor import ETHPredictor

# ---------------------------------------------------------------------------
# Mock historical data (used when yfinance is unreachable via --mock or auto-fallback)
# ---------------------------------------------------------------------------

_MOCK_SEED = 42  # reproducible runs

def _generate_mock_ohlcv(n_days: int = 500, start_price: float = 1800.0) -> pd.DataFrame:
    """Synthetic ETH-USD OHLCV with realistic GBM + mild mean-reversion."""
    rng = np.random.default_rng(_MOCK_SEED)
    prices = [start_price]
    for _ in range(n_days - 1):
        drift = 0.0003
        vol = 0.032
        shock = rng.normal(drift, vol)
        # mild mean-reversion toward $2000
        reversion = 0.005 * (2000 - prices[-1]) / 2000
        prices.append(prices[-1] * (1 + shock + reversion))

    closes = np.array(prices)
    highs = closes * (1 + rng.uniform(0.005, 0.025, n_days))
    lows = closes * (1 - rng.uniform(0.005, 0.025, n_days))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    volumes = rng.uniform(5e8, 2e9, n_days)

    dates = pd.date_range(end="2026-05-11", periods=n_days, freq="D")
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": volumes},
        index=dates,
    )


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    date: str
    current_price: float
    actual_price: float
    actual_direction: str
    predicted_direction: str
    momentum: float          # EMA-12/26 momentum signal
    token_price: float       # price paid per token (the "odds")
    stake_usdc: float        # USDC spent
    pnl: float               # net profit/loss for this trade
    correct: bool
    skipped: bool = False    # True when |momentum| < threshold


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)

    # Computed by summarise()
    n_total: int = 0
    n_bet: int = 0
    n_correct: int = 0
    win_rate: float = 0.0
    total_staked: float = 0.0
    total_pnl: float = 0.0
    roi: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    longest_losing_streak: int = 0

    def summarise(self) -> "BacktestResult":
        bet_trades = [t for t in self.trades if not t.skipped]
        self.n_total = len(self.trades)
        self.n_bet = len(bet_trades)
        self.n_correct = sum(t.correct for t in bet_trades)
        self.win_rate = self.n_correct / self.n_bet if self.n_bet else 0.0
        self.total_staked = sum(t.stake_usdc for t in bet_trades)
        self.total_pnl = sum(t.pnl for t in bet_trades)
        self.roi = self.total_pnl / self.total_staked if self.total_staked else 0.0

        if bet_trades:
            pnls = np.array([t.pnl for t in bet_trades])
            self.sharpe = (pnls.mean() / pnls.std()) * np.sqrt(252) if pnls.std() > 0 else 0.0
            cumulative = np.cumsum(pnls)
            running_max = np.maximum.accumulate(cumulative)
            drawdowns = running_max - cumulative
            self.max_drawdown = float(drawdowns.max())

            # Longest losing streak
            streak = max_streak = 0
            for t in bet_trades:
                if not t.correct:
                    streak += 1
                    max_streak = max(max_streak, streak)
                else:
                    streak = 0
            self.longest_losing_streak = max_streak

        return self


# ---------------------------------------------------------------------------
# Core backtest engine
# ---------------------------------------------------------------------------

def _ema_prediction(close_series: pd.Series) -> tuple[bool, float]:
    """Return (predict_up, momentum) from the EMA-12/26 signal."""
    ema12 = float(close_series.ewm(span=12, adjust=False).mean().iloc[-1])
    ema26 = float(close_series.ewm(span=26, adjust=False).mean().iloc[-1])
    momentum = (ema12 - ema26) / ema26
    return momentum > 0, momentum


def _load_ohlcv(days: int, mock: bool) -> pd.DataFrame:
    if mock:
        print("Using mock ETH-USD data (--mock mode).")
        raw = _generate_mock_ohlcv(n_days=days + 80)
    else:
        try:
            import yfinance as yf
            print(f"Downloading ETH-USD data (last {days + 40} days)...")
            raw = yf.download(
                "ETH-USD", period=f"{days + 40}d", interval="1d", progress=False
            )
            if raw.empty:
                raise RuntimeError("Empty response")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
        except Exception as exc:
            print(f"yfinance unavailable ({exc}), falling back to mock data.")
            raw = _generate_mock_ohlcv(n_days=days + 80)
    return raw


def run_backtest(
    days: int = 365,
    seq_len: int = 60,
    stake: float = 10.0,
    token_price: float = 0.50,
    threshold: float = 0.0,
    max_kelly: float = 1.0,
    mock: bool = False,
) -> BacktestResult:
    """
    Walk-forward backtest.

    Args:
        days:        Number of calendar days of history to backtest over.
        seq_len:     Minimum rows of history required before predicting.
        stake:       Max USDC to bet per trade (Kelly-scaled).
        token_price: Price per YES/NO token (0.5 = fair market, >0.5 = worse odds).
        threshold:   Min absolute momentum required to place a bet.
        max_kelly:   Cap on Kelly fraction (1.0 = full Kelly from momentum).
        mock:        Force use of synthetic data (no network call).
    """
    raw = _load_ohlcv(days, mock)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    df = ETHPredictor._add_technical_indicators(df)
    df.dropna(inplace=True)

    # Keep only the requested backtest window
    df = df.tail(days + seq_len).reset_index()
    date_col = "Date" if "Date" in df.columns else df.index.name or "index"

    if len(df) < seq_len + 2:
        sys.exit(f"ERROR: Not enough data ({len(df)} rows). Try a shorter --days value.")

    result = BacktestResult()

    for i in range(seq_len, len(df) - 1):
        hist_close = df["Close"].iloc[: i + 1]
        current_price = float(hist_close.iloc[-1])
        actual_price = float(df["Close"].iloc[i + 1])
        trade_date = str(df[date_col].iloc[i + 1])[:10]

        predict_up, momentum = _ema_prediction(hist_close)
        actual_up = actual_price > current_price

        # Skip if momentum below threshold
        if abs(momentum) < threshold:
            result.trades.append(
                Trade(
                    date=trade_date,
                    current_price=current_price,
                    actual_price=actual_price,
                    actual_direction="UP" if actual_up else "DOWN",
                    predicted_direction="UP" if predict_up else "DOWN",
                    momentum=momentum,
                    token_price=token_price,
                    stake_usdc=0.0,
                    pnl=0.0,
                    correct=(predict_up == actual_up),
                    skipped=True,
                )
            )
            continue

        # Kelly-inspired sizing: scale stake by |momentum| / 10%
        confidence = min(abs(momentum) / 0.10, max_kelly)
        bet_usdc = round(stake * confidence, 2)

        # P&L: if correct, win (1/token_price - 1) * stake; if wrong, lose stake
        correct = (predict_up == actual_up)
        if correct:
            pnl = round(bet_usdc * (1.0 / token_price - 1.0), 4)
        else:
            pnl = -bet_usdc

        result.trades.append(
            Trade(
                date=trade_date,
                current_price=current_price,
                actual_price=actual_price,
                actual_direction="UP" if actual_up else "DOWN",
                predicted_direction="UP" if predict_up else "DOWN",
                momentum=momentum,
                token_price=token_price,
                stake_usdc=bet_usdc,
                pnl=pnl,
                correct=correct,
                skipped=False,
            )
        )

    return result.summarise()


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_summary(r: BacktestResult, stake: float, token_price: float, threshold: float) -> None:
    sep = "=" * 58
    print(f"\n{sep}")
    print("  ETH Price Predictor — Backtest Results")
    print(sep)
    print(f"  Predictor       : EMA-12/26 momentum fallback")
    print(f"  Stake per trade : ${stake:.2f} USDC (Kelly-scaled)")
    print(f"  Token price     : {token_price:.2f}  (implied prob {token_price:.0%})")
    print(f"  Min threshold   : {threshold:.3f}  momentum")
    print(sep)
    print(f"  Trading days    : {r.n_total}")
    print(f"  Bets placed     : {r.n_bet}  (skipped: {r.n_total - r.n_bet})")
    print(f"  Correct calls   : {r.n_correct}")
    print(f"  Win rate        : {r.win_rate:.1%}")
    print(f"  Total staked    : ${r.total_staked:,.2f}")
    print(f"  Net P&L         : ${r.total_pnl:+,.2f}")
    print(f"  ROI             : {r.roi:+.1%}")
    print(f"  Annualised Sharpe : {r.sharpe:.2f}")
    print(f"  Max drawdown    : ${r.max_drawdown:.2f}")
    print(f"  Longest loss str: {r.longest_losing_streak}")
    print(sep)

    breakeven = 1.0 / (1.0 + 1.0 / token_price - 1.0)
    breakeven = token_price  # win rate needed to break even at these odds
    print(f"  Break-even win rate at {token_price:.2f} odds: {breakeven:.1%}")
    edge = r.win_rate - breakeven
    print(f"  Edge            : {edge:+.1%}  ({'positive' if edge > 0 else 'negative'})")
    print(sep + "\n")


def write_csv(r: BacktestResult, path: str) -> None:
    fields = [
        "date", "current_price", "actual_price", "actual_direction",
        "predicted_direction", "momentum", "token_price",
        "stake_usdc", "pnl", "correct", "skipped",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for t in r.trades:
            writer.writerow({
                "date": t.date,
                "current_price": f"{t.current_price:.2f}",
                "actual_price": f"{t.actual_price:.2f}",
                "actual_direction": t.actual_direction,
                "predicted_direction": t.predicted_direction,
                "momentum": f"{t.momentum:.6f}",
                "token_price": f"{t.token_price:.4f}",
                "stake_usdc": f"{t.stake_usdc:.2f}",
                "pnl": f"{t.pnl:.4f}",
                "correct": t.correct,
                "skipped": t.skipped,
            })
    print(f"Trade log written to {path}  ({len(r.trades)} rows)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Walk-forward backtest of the EMA-trend ETH predictor.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--days", type=int, default=365,
                   help="Calendar days of ETH-USD history to backtest over")
    p.add_argument("--seq-len", type=int, default=60,
                   help="Min rows of history required before making a prediction")
    p.add_argument("--stake", type=float, default=10.0,
                   help="Max USDC stake per trade (Kelly-scaled by momentum)")
    p.add_argument("--odds", type=float, default=0.50,
                   help="Token price / implied probability (0.50 = fair market)")
    p.add_argument("--threshold", type=float, default=0.0,
                   help="Min absolute EMA momentum to place a bet (e.g. 0.005)")
    p.add_argument("--max-kelly", type=float, default=1.0,
                   help="Cap on Kelly fraction (1.0 = full Kelly)")
    p.add_argument("--mock", action="store_true",
                   help="Use synthetic data instead of live yfinance download")
    p.add_argument("--csv", metavar="FILE",
                   help="Write full trade log to this CSV file")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_backtest(
        days=args.days,
        seq_len=args.seq_len,
        stake=args.stake,
        token_price=args.odds,
        threshold=args.threshold,
        max_kelly=args.max_kelly,
        mock=args.mock,
    )
    print_summary(result, stake=args.stake, token_price=args.odds, threshold=args.threshold)
    if args.csv:
        write_csv(result, args.csv)
