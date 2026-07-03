import streamlit as st
from utils import page_setup

page_setup("About This Project", "📖")

st.markdown("""
## What this is

A portfolio-grade, end-to-end **data analytics + machine learning research project**
on the Roundhill Memory ETF (**DRAM**) and the memory-semiconductor industry it
tracks. Everything on this dashboard is produced by a reproducible offline pipeline —
no hand-made charts.

## Architecture

```
Yahoo Finance ─┐                          ┌─ EDA / risk / correlation / events
FRED (macro)  ─┼─► data/raw ─► features ──┼─ ML models (7 families × 3 horizons)
Yahoo news    ─┤              (60 cols)   ├─ Sentiment (VADER + finance lexicon)
Hand-curated  ─┘                          └─ Streamlit dashboard (12 pages)
research CSVs        data/processed  ◄────────────┘
```

Run order: `python run_pipeline.py` → `streamlit run app/Home.py`

## Business questions answered

1. What is the DRAM ETF and what does it actually hold? *(ETF Analysis)*
2. How risky is memory vs diversified semis and the market? *(Risk Analysis)*
3. What makes the ETF move day-to-day? *(Risk → event studies; Sentiment)*
4. How do macro forces interact with the memory cycle? *(Macro Economy)*
5. Can ML forecast it — and how honestly? *(Prediction)*
6. What future supply/demand events should an investor diarise? *(Timeline, Future Fabs)*

## Key methodology decisions

- **Proxy index**: DRAM has ~3 months of history, so long-horizon work uses a
  weighted basket of its core memory holdings, validated at 0.89 daily-return
  correlation over the live window.
- **Return-space modelling**: models predict log-returns (stationary), metrics are
  reported on reconstructed prices, and a persistence baseline is always shown.
- **Chronological splits only** — no shuffling, no look-ahead; price-level features
  are converted to ratios.
- **Curated research data**: timeline/fab/event files are hand-researched CSVs with
  a source column, marked with confidence levels — they are *data*, versioned like code.

## Limitations (read before quoting numbers)

- DRAM's own annualised stats (Sharpe > 20) are artifacts of a 63-day window.
- Sentiment uses a lexicon model on a news archive that only accumulates from the
  project's start date; no historical headline backfill.
- Short-horizon price forecasts barely beat persistence — presented as an honest
  finding about market efficiency, not hidden.
- The monthly-trend test window is one regime (AI bull market); classifier accuracy
  there does not generalise to downcycles.
- Forward-looking timeline entries (2027+) are estimates with confidence labels, not facts.
- Samsung / SK Hynix trade in Seoul: KRX holidays are forward-filled, FX effects
  are embedded in KRW prices.

## Future improvements

FinBERT/LLM sentiment on a licensed historical news corpus · DRAM spot/contract
price data (TrendForce subscription) · walk-forward retraining with expanding
windows · options-implied volatility features · portfolio backtest of the trend
signal · CI pipeline that refreshes data nightly.

## Data sources & references

Yahoo Finance (prices, news feed) · FRED (macro series) · Roundhill Investments
(fund docs) · company IR (Micron, SK Hynix, Samsung, TSMC, Intel) · TrendForce,
Tom's Hardware, DigiTimes, Reuters, DataCenterDynamics (industry reporting) ·
CHIPS for America (fab awards). Full citation list in `docs/` and per-row source
columns in `data/research/*.csv`.

---
*Educational research project. Nothing here is investment advice.*
""")
