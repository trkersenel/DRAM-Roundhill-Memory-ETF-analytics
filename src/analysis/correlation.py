"""Correlation studies: static matrix, rolling 63-day correlation vs key
benchmarks, and lead/lag cross-correlation (does NVDA lead memory stocks?).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, DATA_RAW

UNIVERSE = ["PROXY", "DRAM", "MU", "NVDA", "WDC", "SNDK", "SAMSUNG",
            "SKHYNIX", "SOXX", "SMH", "NASDAQ", "SP500", "US10Y", "DXY"]


def main() -> None:
    matrix = pd.read_parquet(DATA_RAW / "close_matrix.parquet")
    proxy = pd.read_parquet(DATA_PROCESSED / "proxy_ohlc.parquet")["Close"]
    rets = matrix.assign(PROXY=proxy)[UNIVERSE].pct_change()

    corr = rets.corr(min_periods=40)
    corr.to_csv(DATA_PROCESSED / "correlation_matrix.csv")

    rolling = pd.DataFrame({
        f"PROXY_vs_{t}": rets["PROXY"].rolling(63).corr(rets[t])
        for t in ("NVDA", "SOXX", "NASDAQ", "SP500", "US10Y")
    })
    rolling.to_parquet(DATA_PROCESSED / "rolling_correlation.parquet")

    # lag correlation: corr(other_{t-k}, PROXY_t) for k = -10..10
    lags = range(-10, 11)
    lag_rows = []
    for t in ("NVDA", "SOXX", "SP500", "US10Y", "DXY"):
        for k in lags:
            lag_rows.append({
                "other": t, "lag_days": k,
                "corr": rets["PROXY"].corr(rets[t].shift(k)),
            })
    pd.DataFrame(lag_rows).to_csv(DATA_PROCESSED / "lag_correlation.csv", index=False)

    print(corr.loc["PROXY"].round(2).to_string())
    print("correlation artifacts written")


if __name__ == "__main__":
    main()
