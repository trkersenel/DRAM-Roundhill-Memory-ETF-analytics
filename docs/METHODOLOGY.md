# Methodology

## 1. The core problem: 63 days of history

The Roundhill Memory ETF (DRAM) launched on 2 Apr 2026. At project date it has ~63
trading days — insufficient for distributional statistics, correlation estimates, or
supervised learning. Two-track design:

- **Track A — Memory Proxy Index (long history).** A daily-renormalised, weighted
  total-return basket of the ETF's core memory holdings:

  | Member | Weight | Rationale |
  |---|---|---|
  | Micron (MU) | 25% | US DRAM/HBM pure-play, most liquid signal |
  | SK Hynix (000660.KS) | 25% | ETF's largest holding, HBM leader |
  | Samsung (005930.KS) | 20% | Largest DRAM maker (memory is part of a conglomerate) |
  | Western Digital (WDC) | 15% | Storage exposure |
  | SanDisk (SNDK) | 15% | NAND pure-play; only trades since Feb-2025 — weights renormalise before |

  Weights approximate the fund's memory exposure (its actual top weights: SK Hynix
  ~24.8%, Samsung ~16.3%, cash ~15%, Kioxia ~6.6%, SanDisk ~5.1%, Micron ~4.8%).
  Kioxia (listed Dec-2024) is excluded for history; its NAND exposure is covered by
  SNDK/WDC weighting.

- **Track B — DRAM itself (live window).** Used for candlesticks, sentiment overlay
  and validation.

**Validation:** over the overlap window the proxy achieves **0.89 correlation of
daily returns**, annualised tracking error ~45% (driven by DRAM's launch-window
volatility), beta(DRAM→proxy) ≈ 1.11. Stored in `data/processed/proxy_validation.json`
and recomputed every pipeline run.

## 2. Feature engineering

- **Technical (11 indicators):** SMA(10/20/50/200), EMA(12/26/50), MACD(12/26/9),
  RSI(14, Wilder), Bollinger(20, 2σ) incl. %B and width, ATR(14), rolling VWAP(20),
  OBV, 10-day momentum, ADX(14) with ±DI, Stochastic(14,3).
- **Statistical:** 1/5/21-day returns, 21/63-day realised vol and mean return,
  drawdown from ATH.
- **Cross-asset:** 1- and 5-day returns of NVDA, SOXX, SMH, NASDAQ, S&P 500;
  10Y yield level & 5-day change; DXY 5-day return.
- **Macro (FRED, forward-filled to trading days):** Fed funds, CPI YoY, 10Y-2Y
  spread, semiconductor industrial production.
- **Calendar:** day-of-week, month.

Leakage control: price-level features (SMA/EMA/BB/VWAP) are converted to *ratios vs
close*; OBV (unbounded cumsum) is excluded from modelling; the scaler is fit on the
training partition only; splits are strictly chronological.

## 3. Modelling

| Task | Target | Models | Metrics |
|---|---|---|---|
| Next-day price | log-return h=1 → price | Linear, RF, XGB, LGBM, CatBoost, LSTM, GRU | MAE, RMSE, MAPE, R², direction accuracy |
| Next-week price | log-return h=5 → price | same | same |
| Next-month trend | P(close(t+21) > close(t)) | Logistic, RF, XGB, LGBM, CatBoost | accuracy, F1 |

Design choices:
- **Return-space targets.** Prices are non-stationary; predicting them directly lets
  models "win" by echoing the last price. Predicting log-returns and reconstructing
  the price keeps metrics interpretable while forcing models to learn actual signal.
- **Persistence baseline** (price(t+h)=price(t)) reported in every table. A model
  that can't beat it has learned nothing tradable — several don't, and we say so.
- **Sequence models:** 30-day windows, 2-layer LSTM/GRU (64 hidden), dropout 0.2,
  Adam 1e-3, 40 epochs, inputs clipped at ±5σ.
- **Explainability:** XGBoost gain importance + SHAP TreeExplainer on the last 250
  test days (summary bar + beeswarm on the dashboard).

## 4. Sentiment

VADER with a ~45-term finance/memory lexicon extension ("sold out" +2.5, "oversupply"
-2.2, "price hike" +2.2, …). Headlines classified into 6 topic categories by keyword
rules. Scores in [-1,1]; Positive/Neutral/Negative at ±0.05. The archive accumulates
from the Yahoo Finance feed on every pipeline run and is deduplicated on
(headline, ticker).

## 5. Event studies

"Shock days" = days where MU's return exceeds 2.5σ of its own distribution — a
transparent, reproducible stand-in for earnings/guidance events that needs no
earnings-calendar API. For each shock day we record same-day returns of the proxy,
SK Hynix, Samsung, SOXX and NVDA. The catalyst playbook
(`data/research/event_database.csv`) documents recurring event types qualitatively
with historical reactions and sources.

## 6. Risk

CAGR, annualised vol, Sharpe & Sortino (rf = 4%, documented assumption), max
drawdown, daily VaR(95) and CVaR(95), beta vs S&P 500. Assets with <1000 trading
days are flagged on the dashboard: annualising a 63-day window produces absurd
Sharpe values and is explicitly called out rather than hidden.

## 7. Reproducibility

`python run_pipeline.py` rebuilds everything from public sources; raw/processed data
are gitignored, hand-curated research CSVs are versioned. Randomness pinned with
`RANDOM_STATE=42` / `torch.manual_seed`. Each pipeline stage is an independent,
re-runnable script.
