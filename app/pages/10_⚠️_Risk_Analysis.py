import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import (line, load_close_matrix, load_processed_csv,
                   load_processed_parquet, load_proxy, page_setup,
                   TEMPLATE, ACCENT, RED)

page_setup("Risk Analysis", "⚠️")
risk = load_processed_csv("risk_metrics.csv", index_col=0)
matrix = load_close_matrix()
proxy = load_proxy()["Close"]

st.subheader("Risk metrics (2015 → today, daily data)")
st.dataframe(risk.style.format("{:.2f}").background_gradient(
    subset=["sharpe", "sortino"], cmap="RdYlGn")
    .background_gradient(subset=["max_drawdown_pct", "ann_vol_pct"], cmap="RdYlGn_r"),
    use_container_width=True)
st.caption("⚠️ DRAM and SNDK rows annualise fewer than 350 trading days — their CAGR/Sharpe "
           "are statistical artifacts of a short, exceptional window. Compare risk via "
           "daily VaR and beta instead.")

st.subheader("Risk vs return")
long_hist = risk[risk["n_days"] > 1000].reset_index()
fig = px.scatter(long_hist, x="ann_vol_pct", y="cagr_pct", text="ticker",
                 size=long_hist["max_drawdown_pct"].abs(), color="sharpe",
                 color_continuous_scale="RdYlGn", template=TEMPLATE,
                 labels={"ann_vol_pct": "annualised volatility %", "cagr_pct": "CAGR %"},
                 title="Return vs volatility (bubble = max drawdown depth)")
fig.update_traces(textposition="top center")
fig.update_layout(height=480)
st.plotly_chart(fig, use_container_width=True, key="risk_1")

st.subheader("Rolling risk")
rets = matrix.assign(PROXY=proxy).pct_change()
rolling_vol = rets[["PROXY", "SOXX", "SP500"]].rolling(63).std() * (252 ** 0.5) * 100
st.plotly_chart(line({c: rolling_vol[c] for c in rolling_vol.columns},
                     "63-day rolling annualised volatility (%) — memory runs ~2x the index",
                     ytitle="%"), use_container_width=True, key="risk_2")

st.divider()
st.subheader("Correlation structure")
corr = load_processed_csv("correlation_matrix.csv", index_col=0)
fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                           colorscale="RdBu", zmid=0,
                           text=corr.round(2).values, texttemplate="%{text}"))
fig.update_layout(template=TEMPLATE, height=560,
                  title="Daily-return correlation matrix (min. 40 overlapping days)")
st.plotly_chart(fig, use_container_width=True, key="risk_3")

c1, c2 = st.columns(2)
with c1:
    roll = load_processed_parquet("rolling_correlation.parquet")
    st.plotly_chart(line({c.replace("PROXY_vs_", "vs "): roll[c] for c in roll.columns},
                         "63-day rolling correlation of the memory proxy", height=420),
                    use_container_width=True, key="risk_4")
with c2:
    lag = load_processed_csv("lag_correlation.csv")
    fig = px.line(lag, x="lag_days", y="corr", color="other", template=TEMPLATE,
                  title="Lead/lag: corr(other at t−k, proxy at t)",
                  labels={"lag_days": "lag k (days; k>0 = other leads)"})
    fig.add_vline(x=0, line_dash="dot")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True, key="risk_5")
st.caption("Correlation is overwhelmingly contemporaneous (spike at k=0) — public prices "
           "embed news within the day, so simple lead/lag trading signals don't survive.")

st.divider()
st.subheader("Event studies — why the ETF moves")
ev = load_processed_csv("event_study_summary.csv")
c1, c2, c3, c4 = st.columns(4)
vals = dict(zip(ev["metric"], ev["value"]))
c1.metric("Micron shock days (>2.5σ)", int(vals["n_mu_shock_days"]))
c2.metric("Proxy moved same direction", f"{vals['pct_same_direction_proxy']:.0f}%")
c3.metric("Avg |MU| move", f"{vals['avg_abs_MU_move_pct']:.1f}%")
c4.metric("Avg |proxy| move", f"{vals['avg_abs_proxy_move_pct']:.1f}%")
st.markdown("**Micron's biggest single-day shocks — overwhelmingly earnings/guidance days — "
            "propagate to the entire memory complex at roughly half magnitude.** "
            "This is the clearest mechanical answer to *'why does the ETF move?'*: "
            "it reprices whenever any major holding updates the market's view of the memory cycle.")

spill = load_processed_csv("mu_shock_spillover.csv", parse_dates=["date"])
fig = px.scatter(spill, x="MU_ret_pct", y="PROXY_ret_pct", template=TEMPLATE,
                 hover_data=["date", "SKHYNIX_ret_pct", "SOXX_ret_pct"],
                 labels={"MU_ret_pct": "Micron day return %",
                         "PROXY_ret_pct": "memory proxy day return %"},
                 title="Spillover: Micron shock days vs the memory basket")
fig.update_traces(marker=dict(color=ACCENT, size=8, opacity=0.7))
fig.add_hline(y=0, line_dash="dot")
fig.add_vline(x=0, line_dash="dot")
fig.update_layout(height=460)
st.plotly_chart(fig, use_container_width=True, key="risk_6")

big = load_processed_csv("biggest_proxy_moves.csv", parse_dates=["date"])
st.subheader("Largest single-day moves of the memory basket")
st.dataframe(big.style.background_gradient(subset=["return_pct"], cmap="RdYlGn",
                                           vmin=-12, vmax=12),
             use_container_width=True, hide_index=True)

st.subheader("Catalyst playbook")
from utils import load_research_csv
playbook = load_research_csv("event_database.csv")
for _, r in playbook.iterrows():
    with st.expander(f"📌 {r['event']}  ·  {r['category']}"):
        st.markdown(f"""
**Why it matters:** {r['why_it_matters']}

**Historical reaction:** {r['historical_reaction']}

**Expected future impact:** {r['expected_future_impact']}

*Typical timing:* {r['typical_date']}
""")
