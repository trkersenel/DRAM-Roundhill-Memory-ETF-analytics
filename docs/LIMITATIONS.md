# Limitations

Honesty about what this project can and cannot claim.

## Data

1. **63-day ETF history.** All DRAM-specific annualised statistics (CAGR, Sharpe)
   are mathematical artifacts of a short, exceptional launch window and are flagged
   as such on the dashboard. The proxy index mitigates but does not eliminate this:
   it matches the fund's *memory core*, not its cash sleeve, Kioxia, or the smaller
   Taiwanese holdings.
2. **News archive starts at project start.** The Yahoo feed returns only recent
   headlines; there is no licensed historical corpus, so sentiment↔return claims are
   illustrative, not statistically powered. Reuters/Bloomberg/FT content arrives via
   the aggregated feed, not direct (paywalled) APIs.
3. **KRX alignment.** Samsung/SK Hynix prices are forward-filled onto US trading
   days; Korean-holiday gaps and KRW effects are embedded in the series.
4. **Estimate-grade research data.** `ai_memory_market.csv` 2026+ rows and
   fab investment figures are compiled from public reporting, not audited data.
5. **No DRAM contract/spot prices.** The single best fundamental series (TrendForce
   contract prices) is subscription-only and absent; semiconductor industrial
   production is a partial stand-in.

## Modelling

6. **Near-random-walk short horizons.** Best next-day model beats persistence by
   ~0.07pp of MAPE — consistent with weak-form efficiency; treated as a finding,
   not a product. Direction accuracy (~61% next-day) is more interesting but not
   costed for trading (no fees/slippage/backtest).
7. **Single-regime trend evaluation.** The monthly classifier's test window is
   almost entirely an AI-driven bull market; the always-up baseline wins on
   accuracy. Any claim of downturn-detection skill would need multi-cycle
   walk-forward evaluation.
8. **No hyperparameter search.** Models use sensible fixed configs; a tuned
   comparison could reorder the leaderboard (though unlikely to beat persistence
   materially at h=1).
9. **Proxy survivorship.** Basket members are today's leaders; a 2015 investor
   couldn't have known SK Hynix would win HBM. Long-run proxy returns carry
   hindsight bias.

## Research layer

10. **Forward-looking events shift.** Fab dates slip (Micron NY already slipped ~2
    years); timeline rows carry confidence labels and sources so they can be
    audited and updated.
11. **Sentiment lexicon is hand-built.** Domain terms were chosen by the author;
    a FinBERT/LLM classifier would be more robust and is listed as future work.
