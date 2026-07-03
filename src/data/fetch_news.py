"""Collect recent financial news headlines for the ticker universe via the
Yahoo Finance news feed (aggregates Reuters, Bloomberg, CNBC, Barron's,
Investing.com and others).

Headlines are appended to data/raw/news.csv and de-duplicated, so repeated
pipeline runs grow the archive over time.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ALIASES, DATA_RAW

warnings.filterwarnings("ignore")

NEWS_TICKERS = ["DRAM", "MU", "NVDA", "WDC", "SNDK", "SOXX", "SMH"]


def fetch_ticker_news(ticker: str) -> list[dict]:
    rows = []
    try:
        items = yf.Ticker(ticker).news or []
    except Exception as exc:  # feed occasionally 404s for new listings
        print(f"  {ticker}: news fetch failed ({exc})")
        return rows
    for item in items:
        content = item.get("content", item)
        title = content.get("title")
        if not title:
            continue
        pub = content.get("pubDate") or content.get("providerPublishTime")
        provider = (content.get("provider") or {}).get("displayName", "Yahoo Finance")
        summary = content.get("summary", "")
        url = ((content.get("canonicalUrl") or {}).get("url")
               or (content.get("clickThroughUrl") or {}).get("url", ""))
        rows.append({
            "date": pd.to_datetime(pub, errors="coerce"),
            "ticker": ALIASES.get(ticker, ticker),
            "headline": title,
            "summary": summary,
            "source": provider,
            "url": url,
        })
    return rows


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in NEWS_TICKERS:
        got = fetch_ticker_news(t)
        rows.extend(got)
        print(f"  {t:6s} {len(got):3d} headlines")
    new = pd.DataFrame(rows).dropna(subset=["date"])
    if new.empty:
        print("No new headlines fetched.")
        return
    new["date"] = pd.to_datetime(new["date"], utc=True).dt.tz_localize(None)

    out = DATA_RAW / "news.csv"
    if out.exists():
        old = pd.read_csv(out, parse_dates=["date"])
        new = pd.concat([old, new], ignore_index=True)
    new = (new.drop_duplicates(subset=["headline", "ticker"])
              .sort_values("date", ascending=False))
    new.to_csv(out, index=False)
    print(f"news archive: {len(new)} unique headlines")


if __name__ == "__main__":
    main()
