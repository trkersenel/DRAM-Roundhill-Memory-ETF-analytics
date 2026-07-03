"""Download OHLCV history for every ticker in the universe from Yahoo Finance.

Writes one parquet per ticker to data/raw/ plus a combined wide close-price
matrix (data/raw/close_matrix.parquet) aligned on US trading days.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ALIASES, DATA_RAW, HISTORY_START, TICKERS

warnings.filterwarnings("ignore")


def fetch_one(ticker: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(start=HISTORY_START, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["Close"])
    return df


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    closes = {}
    for ticker, name in TICKERS.items():
        alias = ALIASES[ticker]
        df = fetch_one(ticker)
        df.to_parquet(DATA_RAW / f"{alias}.parquet")
        closes[alias] = df["Close"]
        print(f"  {alias:8s} {len(df):5d} rows  {df.index[0].date()} -> {df.index[-1].date()}  ({name})")

    matrix = pd.DataFrame(closes)
    # Align on days when US listings traded; forward-fill Korean listings
    # (KRX holidays differ) but never backfill.
    matrix = matrix.dropna(subset=["SP500"]).ffill()
    matrix.to_parquet(DATA_RAW / "close_matrix.parquet")
    print(f"close_matrix: {matrix.shape[0]} rows x {matrix.shape[1]} tickers")


if __name__ == "__main__":
    main()
