# 🧠 Roundhill Memory ETF (DRAM) — Data Analytics & ML Research Project

An end-to-end research project on the **memory-semiconductor cycle**, studied through
the first ETF built to track it: the **Roundhill Memory ETF (ticker: DRAM**, inception
2 Apr 2026). The project answers not just *what happened* to the ETF, but *why it
happened* and *what may happen next* — combining market data, machine learning, news
sentiment, macroeconomics and hand-researched industry intelligence in an interactive
12-page Streamlit dashboard.

> Educational research project — not investment advice.

---

## Highlights

- **The proxy-index methodology.** DRAM has only ~3 months of trading history. A
  weighted **Memory Proxy Index** (Micron, SK Hynix, Samsung, WDC, SanDisk) provides
  10+ years of it — validated at **0.89 daily-return correlation** with the real ETF
  over its live window.
- **Quantified "why it moves":** on Micron's 75 biggest single-day shocks (>2.5σ,
  overwhelmingly earnings days) the memory basket moved the **same direction 98.7%
  of the time** at roughly half magnitude.
- **7 model families × 3 horizons** (Linear, RF, XGBoost, LightGBM, CatBoost, LSTM,
  GRU) with a persistence baseline, walk-forward-safe chronological splits, SHAP
  explanations — and an *honest* discussion of why short-horizon forecasts barely
  beat a random walk.
- **Researched industry layer:** a sourced 2024→2032 timeline (HBM4, NVIDIA Rubin,
  DDR6, CXL, CHIPS Act), a world map of 29 fabs with status/capex, and a catalyst
  playbook (earnings, FOMC, export controls, earthquakes) with historical reactions.

## Dashboard

| Page | What it shows |
|---|---|
| Overview | Thesis, KPIs, memory cycle vs market |
| Market Dashboard | Multi-asset performance, candlesticks, volume, daily snapshot |
| ETF Analysis | Holdings, proxy validation, monthly-return heatmap, drawdowns |
| Technical Indicators | SMA/EMA/MACD/RSI/Bollinger/ATR/VWAP/OBV/ADX/Stochastic |
| News | Filterable scored headline archive + news timeline |
| Sentiment | VADER + finance lexicon, sentiment vs price, transmission analysis |
| Macro Economy | Fed funds, CPI/inflation, yields, USD, semiconductor production |
| Industry Timeline | 2024→2032 sourced events with confidence levels |
| Future Fabs | World fab map, capex by company, capacity arrival schedule |
| Prediction | Model comparison, actual-vs-predicted, residuals, SHAP beeswarm |
| Risk Analysis | Sharpe/VaR/drawdowns, correlation studies, event studies, playbook |
| About | Methodology, business questions, limitations, references |

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_pipeline.py          # fetch data, build features, train models (~5-10 min)
streamlit run app/Home.py       # launch the dashboard
```

`run_pipeline.py --skip-deep` skips the LSTM/GRU training for a faster run.

## Architecture

```
        ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐
        │ Yahoo Finance│   │     FRED     │   │ Yahoo News   │   │ Hand-curated      │
        │ 13 tickers   │   │ 8 macro srs  │   │ feed         │   │ research CSVs     │
        └──────┬───────┘   └──────┬───────┘   └──────┬───────┘   │ (sourced, with    │
               │                  │                  │           │ confidence levels)│
               ▼                  ▼                  ▼           └────────┬──────────┘
        ┌─────────────────────────────────────────────────┐              │
        │                    data/raw                     │              │
        └──────────────────────┬──────────────────────────┘              │
                               ▼                                         │
        ┌─────────────────────────────────────────────────┐              │
        │  Feature engineering (src/features)             │              │
        │  proxy index · 11 technical indicators ·        │              │
        │  returns/vol/drawdown · cross-asset · macro     │              │
        └──────────────────────┬──────────────────────────┘              │
                               ▼                                         │
   ┌───────────────┬───────────────────┬────────────────────┐            │
   │ EDA · risk ·  │ ML: 7 families ×  │ Sentiment: VADER + │            │
   │ correlation · │ 3 horizons, SHAP  │ finance lexicon    │            │
   │ event studies │ (src/models)      │ (src/sentiment)    │            │
   └───────┬───────┴─────────┬─────────┴──────────┬─────────┘            │
           ▼                 ▼                    ▼                      ▼
        ┌─────────────────────────────────────────────────────────────────┐
        │            data/processed  →  Streamlit dashboard (app/)        │
        └─────────────────────────────────────────────────────────────────┘
```

## Folder structure

```
dram-etf-analytics/
├── config.py                 # tickers, weights, FRED series, paths
├── run_pipeline.py           # one-command pipeline
├── requirements.txt
├── src/
│   ├── data/                 # fetch_market / fetch_macro / fetch_news
│   ├── features/             # technical_indicators, build_features (proxy index)
│   ├── analysis/             # eda, risk, correlation, events
│   ├── models/               # train_ml (5 classical), train_deep (LSTM/GRU)
│   └── sentiment/            # analyze_sentiment
├── data/
│   ├── raw/                  # downloaded (gitignored, reproducible)
│   ├── processed/            # pipeline outputs (gitignored, reproducible)
│   └── research/             # hand-curated, versioned:
│       ├── etf_holdings.csv          #   fund composition
│       ├── industry_timeline.csv     #   2024→2032 events + sources
│       ├── fabs.csv                  #   29 fabs with lat/lon/status/capex
│       ├── event_database.csv        #   catalyst playbook
│       └── ai_memory_market.csv      #   HBM/DRAM/NAND market estimates
├── app/                      # Streamlit: Home + 11 pages
└── docs/                     # METHODOLOGY, DATA_DICTIONARY, INDUSTRY_RESEARCH, LIMITATIONS
```

## Business questions

1. What does the DRAM ETF actually hold, and what risk does that imply?
2. What moves the ETF day-to-day — and can we quantify it?
3. How do rates, inflation and the dollar interact with the memory cycle?
4. Is memory-price momentum forecastable at 1-day / 1-week / 1-month horizons?
5. Which future supply (fabs) and demand (GPU generations, HBM4, DDR6) events
   should an investor put in the calendar for 2026-2032?

## Headline findings

| Question | Finding |
|---|---|
| Proxy validity | 0.89 daily-return corr with DRAM, beta 1.11, over 63 live days |
| Cycle depth | Memory basket max drawdown **-50%** vs -34% for S&P 500 (2015-2026) |
| Event transmission | Micron >2.5σ days → basket same-direction **98.7%** of the time |
| Correlation regime | Proxy↔SOXX ~0.65 long-run, but rolling correlation swings 0.3-0.9 with the cycle |
| Next-day forecast | Best model (RF) MAPE 2.10% vs 2.17% persistence; ~61% direction accuracy |
| Monthly trend | "Always up" beats all classifiers in the 2024-26 bull window — regime dominates |
| Lead/lag | No exploitable daily lead-lag: correlations are contemporaneous (k=0 spike) |

## Data sources

Yahoo Finance (prices, news) · FRED (FEDFUNDS, CPIAUCSL, DGS10/DGS2, T10Y2Y,
DTWEXBGS, IPG3344S, UNRATE) · Roundhill Investments (fund docs) · company IR
(Micron, SK Hynix, Samsung, TSMC, Intel, Kioxia) · TrendForce, Tom's Hardware,
DigiTimes, DataCenterDynamics, Reuters (industry reporting) · CHIPS for America.
Row-level sources live in `data/research/*.csv`; full notes in
[docs/INDUSTRY_RESEARCH.md](docs/INDUSTRY_RESEARCH.md).

## Limitations & future work

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — headline items: 63-day ETF history
(annualised DRAM stats are artifacts), lexicon sentiment on a forward-accumulating
news archive, one-regime trend-model test window, estimate-grade 2027+ market sizing.
Planned: FinBERT sentiment, DRAM contract-price data, walk-forward retraining,
options-implied vol features, nightly CI refresh.
