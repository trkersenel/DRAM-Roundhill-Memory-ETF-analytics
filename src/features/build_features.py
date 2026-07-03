"""Build the modelling datasets.

1. Construct the Memory Proxy Index (PROXY): a weighted total-return basket of
   the ETF's core memory holdings (MU, SK Hynix, Samsung, WDC, SanDisk) with
   10+ years of history, and validate it against DRAM's live window.
2. Attach technical indicators, calendar features, cross-asset returns and
   macro features.
3. Emit supervised-learning matrices for three tasks:
     - next-day close        (regression, horizon=1)
     - next-week close       (regression, horizon=5)
     - next-month direction  (classification, horizon=21, up/down)

Outputs in data/processed/:
   proxy_ohlc.parquet, features_full.parquet, model_dataset.parquet,
   proxy_validation.json, indicators_<TICKER>.parquet (DRAM, MU, NVDA, SOXX)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, DATA_RAW, PROXY_WEIGHTS
from src.features.technical_indicators import add_all_indicators

HORIZONS = {"H1": 1, "H5": 5, "H21": 21}


def build_proxy() -> pd.DataFrame:
    """Weighted memory basket, renormalising weights when a member (SNDK)
    doesn't trade yet. Returns a synthetic OHLCV frame (base = 100)."""
    parts = {}
    for alias in PROXY_WEIGHTS:
        ohlc = pd.read_parquet(DATA_RAW / f"{alias}.parquet")
        parts[alias] = ohlc

    idx = pd.read_parquet(DATA_RAW / "close_matrix.parquet").index
    rets, vol = {}, {}
    for alias, ohlc in parts.items():
        c = ohlc["Close"].reindex(idx).ffill()
        rets[alias] = c.pct_change()
        vol[alias] = ohlc["Volume"].reindex(idx).fillna(0)
    rets = pd.DataFrame(rets)
    weights = pd.Series(PROXY_WEIGHTS)

    # Per-day weight renormalisation over available members
    avail = rets.notna()
    w = avail.mul(weights, axis=1)
    w = w.div(w.sum(axis=1), axis=0)
    proxy_ret = (rets.fillna(0) * w).sum(axis=1)
    proxy_ret.iloc[0] = 0.0

    close = 100 * (1 + proxy_ret).cumprod()
    # Approximate intraday range from members' weighted ranges
    hi_pct, lo_pct = {}, {}
    for alias, ohlc in parts.items():
        o = ohlc.reindex(idx).ffill()
        hi_pct[alias] = (o["High"] / o["Close"] - 1)
        lo_pct[alias] = (o["Low"] / o["Close"] - 1)
    hi = (pd.DataFrame(hi_pct).fillna(0) * w).sum(axis=1)
    lo = (pd.DataFrame(lo_pct).fillna(0) * w).sum(axis=1)

    proxy = pd.DataFrame({
        "Open": close.shift(1).fillna(100),
        "High": close * (1 + hi.clip(lower=0)),
        "Low": close * (1 + lo.clip(upper=0)),
        "Close": close,
        "Volume": pd.DataFrame(vol).sum(axis=1),
    })
    return proxy


def validate_proxy(proxy: pd.DataFrame) -> dict:
    dram = pd.read_parquet(DATA_RAW / "DRAM.parquet")["Close"]
    both = pd.concat([proxy["Close"], dram], axis=1, keys=["PROXY", "DRAM"]).dropna()
    r = both.pct_change().dropna()
    stats = {
        "overlap_days": int(len(both)),
        "daily_return_correlation": float(r["PROXY"].corr(r["DRAM"])),
        "tracking_error_annualised": float((r["PROXY"] - r["DRAM"]).std() * np.sqrt(252)),
        "beta_dram_on_proxy": float(np.polyfit(r["PROXY"], r["DRAM"], 1)[0]),
    }
    return stats


def build_feature_matrix(proxy: pd.DataFrame) -> pd.DataFrame:
    feat = add_all_indicators(proxy)
    close = feat["Close"]

    # returns & rolling stats
    for w in (1, 5, 21):
        feat[f"RET_{w}D"] = close.pct_change(w)
    for w in (21, 63):
        feat[f"VOLAT_{w}D"] = close.pct_change().rolling(w).std() * np.sqrt(252)
        feat[f"ROLLMEAN_{w}D"] = close.pct_change().rolling(w).mean()
    feat["DRAWDOWN"] = close / close.cummax() - 1

    # cross-asset context
    matrix = pd.read_parquet(DATA_RAW / "close_matrix.parquet")
    for t in ("NVDA", "SOXX", "SMH", "NASDAQ", "SP500"):
        feat[f"{t}_RET_1D"] = matrix[t].pct_change().reindex(feat.index)
        feat[f"{t}_RET_5D"] = matrix[t].pct_change(5).reindex(feat.index)
    feat["US10Y"] = matrix["US10Y"].reindex(feat.index).ffill()
    feat["US10Y_CHG_5D"] = feat["US10Y"].diff(5)
    feat["DXY_RET_5D"] = matrix["DXY"].pct_change(5).reindex(feat.index)

    # macro (published series are lagged by nature; ffill uses last known value)
    macro = pd.read_parquet(DATA_RAW / "macro.parquet")
    for col in ("FEDFUNDS", "INFLATION_YOY", "T10Y2Y", "IPG3344S"):
        feat[col] = macro[col].reindex(feat.index).ffill()

    # calendar
    feat["DOW"] = feat.index.dayofweek
    feat["MONTH"] = feat.index.month
    return feat


def add_targets(feat: pd.DataFrame) -> pd.DataFrame:
    close = feat["Close"]
    feat["TARGET_H1"] = close.shift(-1)
    feat["TARGET_H5"] = close.shift(-5)
    feat["TARGET_H21_UP"] = (close.shift(-21) > close).astype(float)
    feat.loc[close.shift(-21).isna(), "TARGET_H21_UP"] = np.nan
    return feat


def main() -> None:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    proxy = build_proxy()
    proxy.to_parquet(DATA_PROCESSED / "proxy_ohlc.parquet")
    stats = validate_proxy(proxy)
    (DATA_PROCESSED / "proxy_validation.json").write_text(json.dumps(stats, indent=2))
    print("proxy validation vs DRAM:", stats)

    feat = build_feature_matrix(proxy)
    feat.to_parquet(DATA_PROCESSED / "features_full.parquet")

    model_ds = add_targets(feat).dropna(subset=["SMA_200"])  # burn-in period
    model_ds.to_parquet(DATA_PROCESSED / "model_dataset.parquet")
    print(f"model dataset: {model_ds.shape[0]} rows x {model_ds.shape[1]} cols "
          f"({model_ds.index[0].date()} -> {model_ds.index[-1].date()})")

    # per-ticker indicator frames for the dashboard
    for alias in ("DRAM", "MU", "NVDA", "SOXX", "SMH", "WDC", "SNDK", "SAMSUNG", "SKHYNIX"):
        ohlc = pd.read_parquet(DATA_RAW / f"{alias}.parquet")
        add_all_indicators(ohlc).to_parquet(DATA_PROCESSED / f"indicators_{alias}.parquet")
    print("per-ticker indicator frames written")


if __name__ == "__main__":
    main()
