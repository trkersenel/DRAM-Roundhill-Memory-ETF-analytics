"""Exploratory data analysis: data-quality report, outliers, distributions,
monthly returns, drawdowns. Results saved to data/processed for the dashboard
and README figures.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, DATA_RAW


def data_quality_report(matrix: pd.DataFrame) -> pd.DataFrame:
    rets = matrix.pct_change()
    rows = []
    for col in matrix.columns:
        s, r = matrix[col], rets[col].dropna()
        z = (r - r.mean()) / r.std()
        rows.append({
            "ticker": col,
            "first_date": s.first_valid_index().date().isoformat(),
            "last_date": s.last_valid_index().date().isoformat(),
            "n_obs": int(s.notna().sum()),
            "missing_pct": round(100 * s.isna().mean(), 2),
            "outlier_days_z3": int((z.abs() > 3).sum()),
            "worst_day_pct": round(100 * r.min(), 2),
            "best_day_pct": round(100 * r.max(), 2),
            "skew": round(r.skew(), 2),
            "kurtosis": round(r.kurtosis(), 2),
        })
    return pd.DataFrame(rows)


def monthly_returns(close: pd.Series) -> pd.DataFrame:
    m = close.resample("ME").last().pct_change() * 100
    out = pd.DataFrame({"ret": m})
    out["year"], out["month"] = out.index.year, out.index.month
    return out.pivot_table(index="year", columns="month", values="ret")


def drawdown_series(close: pd.Series) -> pd.Series:
    return close / close.cummax() - 1


def main() -> None:
    matrix = pd.read_parquet(DATA_RAW / "close_matrix.parquet")
    proxy = pd.read_parquet(DATA_PROCESSED / "proxy_ohlc.parquet")["Close"]
    matrix = matrix.assign(PROXY=proxy)

    dq = data_quality_report(matrix)
    dq.to_csv(DATA_PROCESSED / "data_quality.csv", index=False)
    print(dq.to_string(index=False))

    monthly = monthly_returns(proxy)
    monthly.to_csv(DATA_PROCESSED / "monthly_returns_proxy.csv")

    dd = pd.DataFrame({
        t: drawdown_series(matrix[t].dropna())
        for t in ("PROXY", "MU", "NVDA", "SOXX", "SP500")
    })
    dd.to_parquet(DATA_PROCESSED / "drawdowns.parquet")

    summary = {
        "proxy_max_drawdown_pct": round(100 * dd["PROXY"].min(), 1),
        "proxy_current_drawdown_pct": round(100 * dd["PROXY"].dropna().iloc[-1], 1),
        "proxy_total_return_pct": round(100 * (proxy.iloc[-1] / proxy.iloc[0] - 1), 1),
    }
    (DATA_PROCESSED / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
