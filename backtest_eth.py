"""Walk-forward backtest of the notebook's LSTM/GRU ETH models.

Reproduces the feature set and network shapes of
ETH_Price_Prediction_LSTM_GRU.ipynb (PyTorch instead of Keras), but trades the
predictions without look-ahead:

* The model is retrained on an expanding window every `--retrain-every` days and
  only ever predicts days it has not seen (scalers are fit on the training
  window only).
* At the close of day t the model predicts the close of day t+1. The signal is
  pred_{t+1} / close_t - 1 and the position is held over day t+1.
* Costs are charged on every change in position (default 0.1% per side, the
  notebook's figure).

Usage:
    python backtest_eth.py --csv data/eth_daily.csv            # Date,Open,High,Low,Close[,Volume]
    python backtest_eth.py --csv ... --quick                   # 1 seed, fewer epochs
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

DAYS_PER_YEAR = 365  # crypto trades every day


# --------------------------------------------------------------------------- #
# Features (same formulas as the `ta` package used in the notebook)
# --------------------------------------------------------------------------- #
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    c, h, l = f["Close"], f["High"], f["Low"]
    f["Return_1d"] = c.pct_change()
    f["LogRet_1d"] = np.log1p(f["Return_1d"])
    f["RSI_14"] = rsi(c, 14)
    r = f["RSI_14"]
    f["StochRSI"] = (r - r.rolling(14).min()) / (r.rolling(14).max() - r.rolling(14).min())
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    f["MACD"] = ema12 - ema26
    f["MACD_Signal"] = f["MACD"].ewm(span=9, adjust=False).mean()
    f["MACD_Hist"] = f["MACD"] - f["MACD_Signal"]
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    f["BB_High"], f["BB_Low"] = mid + 2 * sd, mid - 2 * sd
    f["BB_Width"] = (f["BB_High"] - f["BB_Low"]) / c
    tp = (h + l + c) / 3
    mad = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    f["CCI_20"] = (tp - tp.rolling(20).mean()) / (0.015 * mad)
    f["Target_Close"] = c.shift(-1)
    f["Target_LogRet"] = np.log(f["Target_Close"] / c)
    return f


FEATURES = [
    "Close", "High", "Low", "Open",
    "Return_1d", "LogRet_1d", "RSI_14", "StochRSI",
    "MACD", "MACD_Signal", "MACD_Hist",
    "BB_High", "BB_Low", "BB_Width", "CCI_20",
]  # notebook's list minus Volume (not available in every data source)


# --------------------------------------------------------------------------- #
# Models (same shapes as the notebook)
# --------------------------------------------------------------------------- #
class RNN(nn.Module):
    def __init__(self, kind: str, n_feat: int, units: int = 96, dropout: float = 0.2):
        super().__init__()
        cell = nn.LSTM if kind == "LSTM" else nn.GRU
        self.r1 = cell(n_feat, units, batch_first=True)
        self.r2 = cell(units, units // 2, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(units // 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        x, _ = self.r1(x)
        x, _ = self.r2(self.drop(x))
        return self.head(self.drop(x[:, -1]))


def fit_predict(kind, Xtr, ytr, Xva, yva, Xte, seed, epochs, patience=10, lr=1e-3, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = RNN(kind, Xtr.shape[-1])
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xtr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xva_t, yva_t = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    best, best_state, bad = math.inf, None, 0
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.mse_loss(m(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(m(Xva_t), yva_t).item()
        if v < best - 1e-7:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(Xte, dtype=torch.float32)).numpy().ravel()


def windows(Xs, idx, lookback):
    """Sequences ending at (and including) each row in idx."""
    return np.stack([Xs[i - lookback + 1:i + 1] for i in idx])


def walk_forward(feat, kind, target, lookback, train_frac, retrain_every, seeds, epochs):
    """Return a Series of predicted next-day closes, indexed by the prediction date t."""
    X = feat[FEATURES].values
    y = feat["Target_Close" if target == "price" else "Target_LogRet"].values.reshape(-1, 1)
    n = len(feat)
    start = max(int(n * train_frac), lookback + 100)
    preds = np.full(n, np.nan)
    for s in range(start, n, retrain_every):
        e = min(s + retrain_every, n)
        # Row i's target is close_{i+1}. Train only on rows whose target is already
        # known before the first prediction in this block (one day of margin).
        tr_end = s - 1
        Xs_scaler, y_scaler = StandardScaler().fit(X[:tr_end]), StandardScaler().fit(y[:tr_end])
        Xs, ys = Xs_scaler.transform(X), y_scaler.transform(y)
        rows = np.arange(lookback - 1, tr_end)
        n_val = max(int(len(rows) * 0.15), 30)
        tr_rows, va_rows = rows[:-n_val], rows[-n_val:]
        te_rows = np.arange(s, e)
        out = []
        for seed in seeds:
            p = fit_predict(kind, windows(Xs, tr_rows, lookback), ys[tr_rows],
                            windows(Xs, va_rows, lookback), ys[va_rows],
                            windows(Xs, te_rows, lookback), seed, epochs)
            out.append(p)
        p = y_scaler.inverse_transform(np.mean(out, 0).reshape(-1, 1)).ravel()
        close = feat["Close"].values[te_rows]
        preds[te_rows] = p if target == "price" else close * np.exp(p)
        print(f"  {kind}/{target}: trained on {tr_end} rows, predicted {feat.index[s].date()}..{feat.index[e-1].date()}", flush=True)
    return pd.Series(preds, index=feat.index).dropna()


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    name: str
    equity: pd.Series
    position: pd.Series
    stats: dict


def positions_from_signal(exp_ret: pd.Series, thr: float, allow_short: bool) -> pd.Series:
    pos, cur = [], 0.0
    for r in exp_ret.values:
        if r >= thr:
            cur = 1.0
        elif r <= -thr:
            cur = -1.0 if allow_short else 0.0
        pos.append(cur)
    return pd.Series(pos, index=exp_ret.index)


def run(name, pos_t: pd.Series, close: pd.Series, fee: float) -> Result:
    """pos_t is decided at close of day t and earns the return from t to t+1."""
    nxt = close.shift(-1)
    ret = (nxt / close - 1).reindex(pos_t.index)
    turnover = pos_t.diff().abs().fillna(pos_t.abs())
    strat = pos_t * ret - turnover * fee
    strat = strat.dropna()
    eq = (1 + strat).cumprod()
    eq.index = eq.index + pd.Timedelta(days=1)  # equity is realised at t+1's close
    return Result(name, eq, pos_t.loc[strat.index], stats(strat, eq, pos_t.loc[strat.index], turnover.loc[strat.index]))


def stats(r: pd.Series, eq: pd.Series, pos: pd.Series, turnover: pd.Series) -> dict:
    yrs = len(r) / DAYS_PER_YEAR
    total = eq.iloc[-1] - 1
    vol = r.std() * math.sqrt(DAYS_PER_YEAR)
    dd = (eq / eq.cummax() - 1).min()
    dd = min(dd, eq.iloc[0] - 1, 0)
    active = r[pos != 0]
    return {
        "total_return": total,
        "cagr": (1 + total) ** (1 / yrs) - 1 if total > -1 else -1,
        "ann_vol": vol,
        "sharpe": r.mean() / r.std() * math.sqrt(DAYS_PER_YEAR) if r.std() > 0 else 0.0,
        "max_drawdown": dd,
        "exposure": float((pos != 0).mean()),
        "short_share": float((pos < 0).mean()),
        "trades": int((turnover > 0).sum()),
        "win_rate_days_in_market": float((active > 0).mean()) if len(active) else float("nan"),
        "days": len(r),
    }


def random_baseline_pvalue(res: Result, close: pd.Series, fee: float, n=2000, seed=0):
    """Share of random strategies (same positions, shuffled in time) that beat res on Sharpe."""
    rng = np.random.default_rng(seed)
    pos = res.position.values
    beats = 0
    for _ in range(n):
        p = pd.Series(rng.permutation(pos), index=res.position.index)
        if run("rand", p, close, fee).stats["sharpe"] >= res.stats["sharpe"]:
            beats += 1
    return beats / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="backtest_results")
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--retrain-every", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--threshold", type=float, default=0.01)
    ap.add_argument("--drop-last", action="store_true", help="drop the last (possibly partial) candle")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs = 1, 25
    torch.set_num_threads(os.cpu_count() or 1)
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv, parse_dates=["Date"], index_col="Date").sort_index()
    if a.drop_last:
        df = df.iloc[:-1]
    feat = add_features(df[["Open", "High", "Low", "Close"]]).dropna(subset=FEATURES)
    close = feat["Close"]
    print(f"Data: {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} days); usable rows {len(feat)}")

    preds = {}
    for kind in ["GRU", "LSTM"]:
        for target in ["price", "return"]:
            preds[f"{kind}-{target}"] = walk_forward(feat, kind, target, a.lookback, a.train_frac,
                                                    a.retrain_every, range(a.seeds), a.epochs)

    # Common out-of-sample window (drop the last row: its t+1 close is unknown)
    oos = preds["GRU-price"].index[:-1]
    c_oos = close.loc[oos]
    actual_next = close.shift(-1).loc[oos]

    rows, results = [], []
    bh = run("Buy & hold", pd.Series(1.0, index=oos), close, a.fee)
    results.append(bh)
    results.append(run("Always short", pd.Series(-1.0, index=oos), close, a.fee))
    forecast_rows = []
    naive_mae = (actual_next - c_oos).abs().mean()
    for name, p in preds.items():
        p = p.loc[oos]
        exp_ret = p / c_oos - 1
        forecast_rows.append({
            "model": name,
            "MAE": (p - actual_next).abs().mean(),
            "MAE_vs_naive(close_t)": (p - actual_next).abs().mean() / naive_mae,
            "MAPE_%": ((p - actual_next).abs() / actual_next).mean() * 100,
            "direction_hit_rate": float((np.sign(exp_ret) == np.sign(actual_next / c_oos - 1)).mean()),
            "mean_predicted_move_%": exp_ret.mean() * 100,
        })
        for thr in [0.0, 0.005, a.threshold, 0.02]:
            for short in [False, True]:
                label = f"{name} | thr {thr:.1%} | {'long/short' if short else 'long-only'}"
                results.append(run(label, positions_from_signal(exp_ret, thr, short), close, a.fee))

    # The notebook's signal: (pred - ACTUAL NEXT CLOSE)/actual next close -> uses tomorrow's price.
    p = preds["GRU-price"].loc[oos]
    leak = (p - actual_next) / actual_next
    results.append(run("Notebook signal (look-ahead bug), GRU-price thr 1%",
                       positions_from_signal(leak, a.threshold, False), close, a.fee))

    for r in results:
        rows.append({"strategy": r.name, **r.stats})
    table = pd.DataFrame(rows).set_index("strategy")
    fc = pd.DataFrame(forecast_rows).set_index("model")

    # Best few by Sharpe (excluding the look-ahead one) get a random-timing test
    honest = table.drop(index=[i for i in table.index if "look-ahead" in i])
    top = honest.drop(index=["Buy & hold", "Always short"]).sort_values("sharpe", ascending=False).head(3).index
    pvals = {}
    for name in top:
        r = next(x for x in results if x.name == name)
        pvals[name] = random_baseline_pvalue(r, close, a.fee)
    table["p_random_timing"] = pd.Series(pvals)

    pd.set_option("display.width", 220, "display.max_rows", 200)
    fmt = table.copy()
    for col in ["total_return", "cagr", "ann_vol", "max_drawdown", "exposure", "short_share", "win_rate_days_in_market"]:
        fmt[col] = (fmt[col] * 100).round(1)
    fmt["sharpe"] = fmt["sharpe"].round(2)
    print("\nOut-of-sample:", oos[0].date(), "->", (oos[-1] + pd.Timedelta(days=1)).date(), f"({len(oos)} days)")
    print("\nForecast quality\n", fc.round(4))
    print("\nStrategies (%)\n", fmt.sort_values("sharpe", ascending=False))

    table.to_csv(f"{a.out}/strategies.csv")
    fc.to_csv(f"{a.out}/forecasts.csv")
    pd.DataFrame({k: v for k, v in preds.items()}).assign(Close=close, NextClose=close.shift(-1)).dropna(
        subset=["GRU-price"]).to_csv(f"{a.out}/predictions.csv")
    with open(f"{a.out}/summary.json", "w") as fh:
        json.dump({"oos_start": str(oos[0].date()), "oos_end": str((oos[-1] + pd.Timedelta(days=1)).date()),
                   "args": vars(a)}, fh, indent=2)

    # Chart: B&H, the notebook's exact rule (GRU-price, 1%, long-only), best honest, and look-ahead
    nb = f"GRU-price | thr {a.threshold:.1%} | long-only"
    pick = ["Buy & hold", nb, top[0], "Notebook signal (look-ahead bug), GRU-price thr 1%"]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for name in dict.fromkeys(pick):
        r = next(x for x in results if x.name == name)
        ax[0].plot(r.equity.index, r.equity.values, label=f"{name}  (Sharpe {r.stats['sharpe']:.2f})",
                   ls="--" if "look-ahead" in name else "-")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Growth of $1 (log)")
    ax[0].set_title("ETH walk-forward backtest, out of sample, 0.1% fee per side")
    ax[0].legend(fontsize=8)
    ax[1].plot(close.loc[oos].index, close.loc[oos].values, color="k", lw=1)
    ax[1].set_ylabel("ETH close")
    fig.tight_layout()
    fig.savefig(f"{a.out}/equity.png", dpi=150)
    print(f"\nSaved results to {a.out}/")


if __name__ == "__main__":
    main()
