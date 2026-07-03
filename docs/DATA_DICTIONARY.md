# Data Dictionary

## data/raw/

| File | Grain | Columns | Source |
|---|---|---|---|
| `<TICKER>.parquet` (13 files) | trading day | Open, High, Low, Close (adj), Volume | Yahoo Finance, auto-adjusted |
| `close_matrix.parquet` | US trading day | one close column per ticker alias | derived; KRX names forward-filled |
| `macro.parquet` | calendar day (ffilled) | FEDFUNDS, CPIAUCSL, DGS10, DGS2, T10Y2Y, DTWEXBGS, IPG3344S, UNRATE, INFLATION_YOY | FRED |
| `news.csv` | headline | date, ticker, headline, summary, source, url | Yahoo Finance news feed |

Ticker aliases: DRAM, MU, NVDA, WDC, SNDK, SAMSUNG (005930.KS), SKHYNIX (000660.KS),
SOXX, SMH, NASDAQ (^IXIC), SP500 (^GSPC), US10Y (^TNX), DXY (DX-Y.NYB).

## data/processed/

| File | Description |
|---|---|
| `proxy_ohlc.parquet` | Memory Proxy Index synthetic OHLCV, base 100 at 2015-01-02 |
| `proxy_validation.json` | overlap days, daily-return corr, tracking error, beta vs DRAM |
| `features_full.parquet` | proxy OHLCV + all engineered features (60 cols) |
| `model_dataset.parquet` | features + TARGET_H1 / TARGET_H5 / TARGET_H21_UP, post burn-in |
| `indicators_<TICKER>.parquet` | full indicator set per display ticker (9 files) |
| `data_quality.csv` | per ticker: coverage, missing %, z>3 outlier days, skew, kurtosis |
| `monthly_returns_proxy.csv` | year × month return matrix (%) |
| `drawdowns.parquet` | drawdown-from-ATH series (PROXY, MU, NVDA, SOXX, SP500) |
| `eda_summary.json` | headline EDA stats |
| `risk_metrics.csv` | CAGR, vol, Sharpe, Sortino, maxDD, VaR/CVaR(95), beta per asset |
| `correlation_matrix.csv` | daily-return correlations, 14-asset universe |
| `rolling_correlation.parquet` | 63-day rolling corr of proxy vs NVDA/SOXX/NASDAQ/SP500/US10Y |
| `lag_correlation.csv` | corr(other t−k, proxy t) for k ∈ [−10, 10] |
| `biggest_proxy_moves.csv` | 15 largest single-day basket moves |
| `mu_shock_spillover.csv` | MU >2.5σ days with same-day peer returns |
| `event_study_summary.csv` | spillover statistics |
| `news_scored.csv` | news + sentiment_score, sentiment label, category |
| `daily_sentiment.csv` | daily average sentiment + headline count |
| `model_metrics.csv` | MAE/RMSE/MAPE/R²/direction-acc per model × horizon (incl. baseline) |
| `trend_metrics.csv` | accuracy/F1 per classifier + always-up baseline |
| `predictions_H1.parquet`, `predictions_H5.parquet` | test-period actual + per-model predicted prices |
| `trend_predictions.parquet` | predicted monthly up-probabilities + actual |
| `feature_importance.csv` | XGBoost gain importance (next-week model) |
| `shap_summary.csv`, `shap_values.parquet`, `shap_sample.parquet` | SHAP artifacts, last 250 test days |

## data/research/ (hand-curated, versioned, sourced)

| File | Columns | Notes |
|---|---|---|
| `etf_holdings.csv` | holding, ticker, weight_pct, country, segment, role_in_memory_chain | fund snapshot, mid-2026 |
| `industry_timeline.csv` | date, company, category, event, description, expected_impact, confidence, source | 25 events 2024→2032; confidence ∈ {Realized, High, Medium, Low} |
| `fabs.csv` | fab, company, location, country, lat, lon, type, status, year_operational, investment_usd_b, note | 29 facilities; investments are public-reporting approximations |
| `event_database.csv` | event, typical_date, category, why_it_matters, historical_reaction, expected_future_impact | catalyst playbook |
| `ai_memory_market.csv` | year, hbm/dram/nand market $B, AI server units, hyperscaler capex, GPU shipments | 2022-2025 from public reporting; 2026+ estimate-grade |

## Engineered feature glossary (model_dataset.parquet)

| Feature | Definition |
|---|---|
| `SMA_w`, `EMA_s` | moving averages; modelling uses ratio-to-close form |
| `MACD`, `MACD_SIGNAL`, `MACD_HIST` | 12/26 EMA spread, 9-EMA signal, difference |
| `RSI_14` | Wilder relative strength, EWM smoothing |
| `BB_PCT`, `BB_WIDTH` | position within / width of 20-day ±2σ bands |
| `ATR_14` | Wilder-smoothed true range |
| `VWAP_20` | 20-day rolling volume-weighted price (ratio form) |
| `MOM_10` | 10-day % change |
| `ADX`, `PLUS_DI`, `MINUS_DI` | trend strength / directional indices |
| `STOCH_K`, `STOCH_D` | stochastic oscillator (14, 3) |
| `RET_wD`, `VOLAT_wD`, `ROLLMEAN_wD` | trailing returns / annualised vol / mean |
| `DRAWDOWN` | close / cumulative max − 1 |
| `<T>_RET_1D/5D` | same-day and 5-day returns of NVDA/SOXX/SMH/NASDAQ/SP500 |
| `US10Y`, `US10Y_CHG_5D`, `DXY_RET_5D` | rate level/change, dollar momentum |
| `FEDFUNDS`, `INFLATION_YOY`, `T10Y2Y`, `IPG3344S` | macro context (last published value) |
| `DOW`, `MONTH` | calendar |
| `TARGET_H1`, `TARGET_H5` | close at t+1 / t+5 (models fit the log-return) |
| `TARGET_H21_UP` | 1 if close(t+21) > close(t) |
