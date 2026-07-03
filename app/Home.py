"""Overview — landing page of the DRAM ETF research dashboard."""
import streamlit as st
from utils import (load_close_matrix, load_processed_csv, load_proxy,
                   page_setup, proxy_validation, line)

page_setup("Roundhill Memory ETF (DRAM) — Research Dashboard", "🧠")

st.markdown("""
**An end-to-end data analytics & machine learning study of the memory-semiconductor
cycle through the first ETF built to track it.**

The Roundhill Memory ETF (**DRAM**, launched 2 Apr 2026) holds the companies that
manufacture the world's DRAM, HBM and NAND — SK Hynix, Samsung, Micron, Kioxia,
SanDisk and peers. This project answers three questions:

1. **What happened?** — price action, risk and cross-asset behaviour of the memory complex
2. **Why did it happen?** — earnings shocks, AI/HBM demand, policy events, macro forces
3. **What may happen next?** — ML forecasts plus a researched 2026-2032 industry timeline
""")

matrix = load_close_matrix()
proxy = load_proxy()["Close"]
val = proxy_validation()
risk = load_processed_csv("risk_metrics.csv", index_col=0)

dram = matrix["DRAM"].dropna()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("DRAM last close", f"${dram.iloc[-1]:,.2f}",
          f"{100*(dram.iloc[-1]/dram.iloc[-2]-1):+.2f}% d/d")
c2.metric("Since launch (Apr 2026)", f"{100*(dram.iloc[-1]/dram.iloc[0]-1):+.1f}%")
c3.metric("Memory proxy, 10y CAGR", f"{risk.loc['PROXY','cagr_pct']:.1f}%")
c4.metric("Proxy ↔ DRAM daily corr.", f"{val['daily_return_correlation']:.2f}",
          help="Correlation of daily returns over the ETF's live window — "
               "validates using the long-history proxy for modelling.")
c5.metric("Proxy max drawdown", f"{risk.loc['PROXY','max_drawdown_pct']:.0f}%")

st.divider()

left, right = st.columns((3, 2))
with left:
    st.plotly_chart(line(
        {"Memory Proxy Index": proxy, "SOXX": matrix["SOXX"],
         "NASDAQ": matrix["NASDAQ"], "S&P 500": matrix["SP500"]},
        "The memory cycle vs the market — normalised to 100 (2015)",
        normalize=True, height=460), use_container_width=True)
with right:
    st.plotly_chart(line(
        {"DRAM ETF": dram,
         "Proxy (rebased)": proxy.reindex(dram.index) * dram.iloc[0] / proxy.reindex(dram.index).iloc[0]},
        "DRAM ETF vs its long-history proxy (live window)", height=460),
        use_container_width=True)

st.markdown("""
### The thesis in one paragraph
AI accelerators changed the memory business. A single NVIDIA Rubin-class GPU carries
an order of magnitude more high-bandwidth memory (HBM) than a server CPU socket, HBM
wafers consume ~3x the capacity of standard DRAM, and all three manufacturers have
shifted capex toward it. The result is the 2024-2026 "memory supercycle" — and DRAM
is the first US ETF that isolates it. Use the sidebar to explore each layer of the
analysis: market data → technicals → news & sentiment → macro → industry research →
ML forecasts → risk.

**Navigation:** every page is self-contained; start with *Market Dashboard* for
context or jump to *Prediction* for the modelling results.
""")
st.caption("Data: Yahoo Finance, FRED, Roundhill, TrendForce/company disclosures "
           "(see About). Educational research project — not investment advice.")
