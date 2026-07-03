import pandas as pd
import plotly.express as px
import streamlit as st
from utils import (candlestick, line, load_close_matrix, load_ohlc,
                   page_setup, ticker_label, TEMPLATE)

page_setup("Market Dashboard", "📊")
matrix = load_close_matrix()

st.subheader("Cross-asset performance")
window = st.radio("Window", ["3M", "6M", "1Y", "3Y", "5Y", "Max"], index=2, horizontal=True)
days = {"3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "5Y": 1260, "Max": len(matrix)}[window]
sel = st.multiselect("Compare", list(matrix.columns),
                     default=["DRAM", "MU", "NVDA", "SKHYNIX", "SOXX", "SP500"])
sub = matrix.iloc[-days:]
st.plotly_chart(line({t: sub[t] for t in sel},
                     f"Total return, normalised to 100 ({window})", normalize=True),
                use_container_width=True)

st.subheader("Candlestick")
alias = st.selectbox("Ticker", ["DRAM", "MU", "NVDA", "WDC", "SNDK", "SAMSUNG",
                                "SKHYNIX", "SOXX", "SMH"], format_func=ticker_label)
ohlc = load_ohlc(alias).iloc[-days:]
st.plotly_chart(candlestick(ohlc, ticker_label(alias)), use_container_width=True)

vol = ohlc["Volume"]
fig = px.bar(x=vol.index, y=vol, labels={"x": "", "y": "Shares"},
             title="Daily volume", template=TEMPLATE)
fig.update_traces(marker_color="#6C5CE7")
fig.update_layout(height=260)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Daily snapshot")
rets = matrix.pct_change().iloc[-1] * 100
snap = pd.DataFrame({
    "Last close": matrix.iloc[-1].round(2),
    "1-day %": rets.round(2),
    "1-month %": (matrix.pct_change(21).iloc[-1] * 100).round(2),
    "YTD %": (100 * (matrix.iloc[-1] / matrix[matrix.index.year == matrix.index[-1].year].iloc[0] - 1)).round(2),
})
st.dataframe(snap.style.background_gradient(subset=["1-day %", "1-month %", "YTD %"],
                                            cmap="RdYlGn", vmin=-5, vmax=5),
             use_container_width=True)
