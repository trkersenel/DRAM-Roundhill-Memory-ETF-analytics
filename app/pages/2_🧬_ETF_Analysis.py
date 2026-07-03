import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import (line, load_close_matrix, load_processed_csv,
                   load_processed_parquet, load_proxy, load_research_csv,
                   page_setup, proxy_validation, TEMPLATE, ACCENT)

page_setup("ETF Analysis", "🧬")
matrix = load_close_matrix()
proxy = load_proxy()["Close"]

st.subheader("What's inside DRAM?")
hold = load_research_csv("etf_holdings.csv")
c1, c2 = st.columns((1, 1))
with c1:
    fig = px.pie(hold, names="holding", values="weight_pct", hole=0.45,
                 template=TEMPLATE, title="Holdings weight (%)")
    fig.update_layout(height=430, showlegend=False)
    fig.update_traces(textinfo="label+percent")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    seg = hold.groupby("segment")["weight_pct"].sum().sort_values()
    fig = px.bar(x=seg.values, y=seg.index, orientation="h", template=TEMPLATE,
                 title="Exposure by memory segment", labels={"x": "weight %", "y": ""})
    fig.update_traces(marker_color=ACCENT)
    fig.update_layout(height=430)
    st.plotly_chart(fig, use_container_width=True)
st.dataframe(hold, use_container_width=True, hide_index=True)

st.divider()
st.subheader("The proxy-index methodology")
val = proxy_validation()
st.markdown(f"""
DRAM has traded for only **{val['overlap_days']} days**, far too little for
statistics or ML. We therefore build a **Memory Proxy Index** — a weighted basket of
MU, SK Hynix, Samsung, WDC and SanDisk mirroring the ETF's memory exposure — and
validate it over the live window:
**daily-return correlation {val['daily_return_correlation']:.2f}**, beta
{val['beta_dram_on_proxy']:.2f}. Long-history analyses in this project use the proxy;
live-window analyses use the ETF itself.
""")
dram = matrix["DRAM"].dropna()
p = proxy.reindex(dram.index)
st.plotly_chart(line({"DRAM ETF": dram, "Proxy (rebased)": p * dram.iloc[0] / p.iloc[0]},
                     "Validation: DRAM vs proxy over the live window"),
                use_container_width=True)

st.divider()
st.subheader("Monthly returns of the memory cycle (proxy, %)")
monthly = load_processed_csv("monthly_returns_proxy.csv", index_col=0)
fig = go.Figure(go.Heatmap(
    z=monthly.values, x=[f"M{c}" for c in monthly.columns], y=monthly.index,
    colorscale="RdYlGn", zmid=0, text=monthly.round(1).values,
    texttemplate="%{text}", colorbar_title="%"))
fig.update_layout(template=TEMPLATE, height=480,
                  title="Memory is violently seasonal-cyclical — full years of gains and losses cluster")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Drawdown profile")
dd = load_processed_parquet("drawdowns.parquet")
st.plotly_chart(line({c: dd[c] * 100 for c in ("PROXY", "SOXX", "SP500")},
                     "Drawdown from all-time high (%) — memory cycles cut ~50% deep",
                     ytitle="%"), use_container_width=True)
