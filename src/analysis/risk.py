"""Risk metrics per asset: annualised return/volatility, Sharpe, Sortino,
max drawdown, VaR/CVaR, beta vs S&P 500. Saved to data/processed/risk_metrics.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, DATA_RAW

TRADING_DAYS = 252
RISK_FREE = 0.04  # ~2026 short-rate assumption, documented in METHODOLOGY.md


def metrics(close: pd.Series, market: pd.Series) -> dict:
    close = close.dropna()
    r = close.pct_change().dropna()
    if len(r) < 30:
        return {}
    years = len(r) / TRADING_DAYS
    cagr = (close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    dd = (close / close.cummax() - 1).min()
    mkt = market.pct_change().reindex(r.index).dropna()
    aligned = r.reindex(mkt.index)
    beta = float(np.cov(aligned, mkt)[0, 1] / mkt.var()) if len(mkt) > 30 else np.nan
    var95 = np.percentile(r, 5)
    return {
        "n_days": len(r),
        "cagr_pct": round(100 * cagr, 2),
        "ann_vol_pct": round(100 * vol, 2),
        "sharpe": round((cagr - RISK_FREE) / vol, 2),
        "sortino": round((cagr - RISK_FREE) / downside, 2) if downside else np.nan,
        "max_drawdown_pct": round(100 * dd, 2),
        "var_95_daily_pct": round(100 * var95, 2),
        "cvar_95_daily_pct": round(100 * r[r <= var95].mean(), 2),
        "beta_vs_sp500": round(beta, 2),
    }


def main() -> None:
    matrix = pd.read_parquet(DATA_RAW / "close_matrix.parquet")
    proxy = pd.read_parquet(DATA_PROCESSED / "proxy_ohlc.parquet")["Close"]
    matrix = matrix.assign(PROXY=proxy)
    market = matrix["SP500"]

    rows = {}
    for t in ("DRAM", "PROXY", "MU", "NVDA", "WDC", "SNDK", "SAMSUNG",
              "SKHYNIX", "SOXX", "SMH", "NASDAQ", "SP500"):
        m = metrics(matrix[t], market)
        if m:
            rows[t] = m
    out = pd.DataFrame(rows).T
    out.index.name = "ticker"
    out.to_csv(DATA_PROCESSED / "risk_metrics.csv")
    print(out.to_string())


if __name__ == "__main__":
    main()
