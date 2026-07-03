"""LSTM and GRU sequence models (PyTorch) for next-day and next-week
log-returns, evaluated on the same chronological hold-out and price-space
metrics as the classical models so the comparison table is apples-to-apples.

Appends results to data/processed/model_metrics.csv and adds prediction
columns to predictions_H{1,5}.parquet.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, RANDOM_STATE, TEST_FRACTION

warnings.filterwarnings("ignore")
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

SEQ_LEN = 30
EPOCHS = 40
HIDDEN = 64
BATCH = 64
DEVICE = "cpu"

EXCLUDE = {"Open", "High", "Low", "Volume", "TARGET_H1", "TARGET_H5",
           "TARGET_H21_UP", "OBV"}


class RNNModel(nn.Module):
    def __init__(self, n_features: int, kind: str):
        super().__init__()
        rnn_cls = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = rnn_cls(n_features, HIDDEN, num_layers=2,
                           batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 32), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    xs, ys = [], []
    for i in range(seq_len, len(X)):
        xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.stack(xs), np.array(ys)


def train_one(kind: str, X_tr, y_tr, X_te) -> np.ndarray:
    model = RNNModel(X_tr.shape[-1], kind).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    n = len(Xt)
    model.train()
    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X_te, dtype=torch.float32)).numpy()


def run(horizon: int, tag: str) -> list[dict]:
    ds = pd.read_parquet(DATA_PROCESSED / "model_dataset.parquet")
    close_all = ds["Close"].copy()
    for col in [c for c in ds.columns if c.startswith(("SMA_", "EMA_", "BB_MID",
                "BB_UPPER", "BB_LOWER", "VWAP"))]:
        ds[col] = ds[col] / close_all - 1
    features = [c for c in ds.columns if c not in EXCLUDE and c != "Close"]

    target_col = f"TARGET_H{horizon}"
    data = ds.dropna(subset=[target_col])
    y = np.log(data[target_col] / data["Close"]).values
    split = int(len(data) * (1 - TEST_FRACTION))

    scaler = StandardScaler().fit(data[features].iloc[:split])
    X = scaler.transform(data[features]).clip(-5, 5)

    X_seq, y_seq = make_sequences(X, y, SEQ_LEN)
    seq_split = split - SEQ_LEN
    X_tr, y_tr = X_seq[:seq_split], y_seq[:seq_split]
    X_te = X_seq[seq_split:]
    test_idx = data.index[split:]
    close_te = data["Close"].iloc[split:]
    price_te = data[target_col].iloc[split:]
    y_te = y[split:]

    preds_file = DATA_PROCESSED / f"predictions_H{horizon}.parquet"
    preds = pd.read_parquet(preds_file)
    rows = []
    for kind in ("LSTM", "GRU"):
        pred_lr = train_one(kind, X_tr, y_tr, X_te)
        pred_price = close_te.values * np.exp(pred_lr)
        rows.append({
            "horizon": tag, "model": kind,
            "MAE": mean_absolute_error(price_te, pred_price),
            "RMSE": np.sqrt(mean_squared_error(price_te, pred_price)),
            "MAPE_pct": 100 * np.mean(np.abs((price_te.values - pred_price) / price_te.values)),
            "R2": r2_score(price_te, pred_price),
            "dir_accuracy_pct": 100 * float((np.sign(pred_lr) == np.sign(y_te)).mean()),
        })
        preds[kind] = pd.Series(pred_price, index=test_idx)
        print(f"H{horizon} {kind}: MAPE {rows[-1]['MAPE_pct']:.2f}%  "
              f"dir-acc {rows[-1]['dir_accuracy_pct']:.1f}%")
    preds.to_parquet(preds_file)
    return rows


def main() -> None:
    all_rows = []
    for horizon, tag in ((1, "next_day"), (5, "next_week")):
        all_rows += run(horizon, tag)
    metrics = pd.read_csv(DATA_PROCESSED / "model_metrics.csv")
    metrics = metrics[~metrics["model"].isin(["LSTM", "GRU"])]
    metrics = pd.concat([metrics, pd.DataFrame(all_rows).round(4)], ignore_index=True)
    metrics.to_csv(DATA_PROCESSED / "model_metrics.csv", index=False)
    print("deep model metrics appended")


if __name__ == "__main__":
    main()
