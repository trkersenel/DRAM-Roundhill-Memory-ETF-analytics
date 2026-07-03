"""Headline sentiment scoring.

Uses VADER augmented with a finance/memory-industry lexicon (VADER alone
misses domain phrases like "sold out", "price hike", "oversupply").
Also classifies each headline into a topic category via keyword rules.

Output: data/processed/news_scored.csv and daily_sentiment.csv
"""
import sys
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, DATA_RAW

FINANCE_LEXICON = {
    # bullish for memory suppliers
    "sold out": 2.5, "shortage": 1.8, "undersupply": 1.8, "price hike": 2.2,
    "price increase": 2.0, "record": 1.5, "beat": 1.8, "beats": 1.8,
    "upgrade": 1.8, "upgraded": 1.8, "outperform": 1.5, "rally": 1.5,
    "surge": 1.8, "soar": 2.0, "soars": 2.0, "buyback": 1.2, "raise": 1.0,
    "supercycle": 2.0, "capacity expansion": 0.8, "demand": 0.6,
    # bearish
    "oversupply": -2.2, "glut": -2.5, "inventory correction": -2.0,
    "downgrade": -1.8, "downgraded": -1.8, "miss": -1.8, "misses": -1.8,
    "cut": -1.2, "cuts": -1.2, "layoff": -1.5, "layoffs": -1.5,
    "restriction": -1.2, "restrictions": -1.2, "tariff": -1.0, "tariffs": -1.0,
    "ban": -1.5, "probe": -1.2, "lawsuit": -1.2, "plunge": -2.0,
    "sink": -1.8, "slump": -1.8, "selloff": -1.8, "bubble": -1.5,
}

CATEGORIES = {
    "Earnings": ["earnings", "revenue", "profit", "guidance", "quarter", "eps", "forecast"],
    "AI / HBM demand": ["ai", "hbm", "artificial intelligence", "data center",
                        "datacenter", "gpu", "nvidia", "accelerator", "blackwell", "rubin"],
    "Pricing / cycle": ["price", "prices", "contract", "spot", "oversupply",
                        "shortage", "supercycle", "cycle", "inventory"],
    "Policy / trade": ["tariff", "export", "china", "restriction", "chips act",
                       "subsidy", "ban", "sanction"],
    "Capacity / fabs": ["fab", "plant", "capacity", "capex", "construction",
                        "factory", "expansion", "investment"],
    "Markets": ["stock", "shares", "etf", "rally", "selloff", "analyst",
                "target", "upgrade", "downgrade"],
}


def categorize(text: str) -> str:
    t = text.lower()
    for cat, kws in CATEGORIES.items():
        if any(k in t for k in kws):
            return cat
    return "Other"


def main() -> None:
    news = pd.read_csv(DATA_RAW / "news.csv", parse_dates=["date"])
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(FINANCE_LEXICON)

    text = (news["headline"].fillna("") + ". " + news["summary"].fillna("")).str.strip()
    news["sentiment_score"] = [analyzer.polarity_scores(t)["compound"] for t in text]
    news["sentiment"] = pd.cut(news["sentiment_score"], [-1.01, -0.05, 0.05, 1.01],
                               labels=["Negative", "Neutral", "Positive"])
    news["category"] = [categorize(t) for t in text]

    news.to_csv(DATA_PROCESSED / "news_scored.csv", index=False)

    daily = (news.assign(day=news["date"].dt.normalize())
                 .groupby("day")["sentiment_score"]
                 .agg(["mean", "count"])
                 .rename(columns={"mean": "avg_sentiment", "count": "n_headlines"}))
    daily.to_csv(DATA_PROCESSED / "daily_sentiment.csv")

    print(news["sentiment"].value_counts().to_string())
    print(news["category"].value_counts().to_string())
    print(f"scored {len(news)} headlines over "
          f"{news['date'].min().date()} -> {news['date'].max().date()}")


if __name__ == "__main__":
    main()
