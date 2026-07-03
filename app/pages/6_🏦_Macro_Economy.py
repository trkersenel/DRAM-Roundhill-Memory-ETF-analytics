import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from utils import (line, load_close_matrix, load_macro, load_proxy,
                   page_setup, TEMPLATE, ACCENT, RED)

page_setup("Macro Economy", "🏦")
macro = load_macro()
matrix = load_close_matrix()
proxy = load_proxy()["Close"]

st.markdown("""
Memory stocks are **long-duration, high-beta growth assets**: their value sits in
cyclical earnings years away, so discount rates (Fed policy, 10-year yields), the
dollar (Korean/Taiwanese revenue translation) and industrial production all move the
complex. Data: FRED, daily-forward-filled.
""")

c1, c2, c3, c4 = st.columns(4)
last = macro.ffill().iloc[-1]
c1.metric("Fed Funds", f"{last['FEDFUNDS']:.2f}%")
c2.metric("CPI inflation YoY", f"{last['INFLATION_YOY']:.1f}%")
c3.metric("10Y Treasury", f"{last['DGS10']:.2f}%")
c4.metric("10Y-2Y spread", f"{last['T10Y2Y']:+.2f}%")

tabs = st.tabs(["Rates & inflation", "USD & yield curve", "Semiconductor production",
                "Macro vs memory cycle"])

with tabs[0]:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=macro.index, y=macro["FEDFUNDS"], name="Fed Funds %",
                             line=dict(color=ACCENT)))
    fig.add_trace(go.Scatter(x=macro.index, y=macro["DGS10"], name="10Y yield %",
                             line=dict(color="#2D3436", width=1)))
    fig.add_trace(go.Scatter(x=macro.index, y=macro["INFLATION_YOY"],
                             name="CPI YoY %", line=dict(color=RED, width=1)),
                  secondary_y=True)
    fig.update_layout(template=TEMPLATE, height=460,
                      title="Policy rate, long yields and inflation")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The 2022 hiking cycle coincided with the worst memory downcycle since 2008; "
               "the 2024-2026 easing phase overlapped the AI-driven upcycle.")

with tabs[1]:
    st.plotly_chart(line({"Trade-weighted USD (FRED)": macro["DTWEXBGS"].dropna(),
                          "DXY (market)": matrix["DXY"]},
                         "US dollar — a stronger USD pressures KRW/TWD-revenue holdings",
                         height=400), use_container_width=True)
    st.plotly_chart(line({"10Y-2Y spread %": macro["T10Y2Y"].dropna()},
                         "Yield-curve slope — inversions preceded both recent memory downcycles",
                         height=340), use_container_width=True)

with tabs[2]:
    st.plotly_chart(line({"US semiconductor industrial production (IPG3344S)":
                          macro["IPG3344S"].dropna()},
                         "US semiconductor & component production index",
                         height=420), use_container_width=True)
    st.caption("A physical-output measure of the chip cycle — note the AI-era acceleration after 2023.")

with tabs[3]:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=proxy.index, y=proxy, name="Memory proxy",
                             line=dict(color=ACCENT)))
    fig.add_trace(go.Scatter(x=macro.index, y=macro["FEDFUNDS"], name="Fed Funds %",
                             line=dict(color=RED, width=1.5)), secondary_y=True)
    fig.update_layout(template=TEMPLATE, height=480,
                      title="Memory cycle (log scale) vs the policy rate")
    fig.update_yaxes(type="log", secondary_y=False)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
**Reading the overlay:** rate *peaks* (2019, 2023) roughly coincided with memory
cycle troughs — tightening ends when demand has already been crushed, which is
exactly when the next memory upcycle starts. AI demand broke part of this pattern
in 2024-2026: the cycle turned before meaningful easing arrived, because HBM demand
was policy-insensitive.
""")
