import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from utils import load_indicators, page_setup, ticker_label, TEMPLATE, GREEN, RED, ACCENT

page_setup("Technical Indicators", "📐")

alias = st.selectbox("Ticker", ["DRAM", "MU", "NVDA", "WDC", "SNDK", "SAMSUNG",
                                "SKHYNIX", "SOXX", "SMH"], format_func=ticker_label)
lookback = st.slider("Lookback (trading days)", 60, 1250, 252, step=30)
df = load_indicators(alias).iloc[-lookback:]

# ------------------------------------------------ price + overlays
overlays = st.multiselect("Overlays", ["SMA_20", "SMA_50", "SMA_200", "EMA_12",
                                       "EMA_26", "VWAP_20", "Bollinger"],
                          default=["SMA_50", "Bollinger"])
fig = go.Figure(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
                               low=df["Low"], close=df["Close"], name="OHLC",
                               increasing_line_color=GREEN, decreasing_line_color=RED))
for o in overlays:
    if o == "Bollinger":
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_UPPER"], name="BB upper",
                                 line=dict(width=1, color="#B2BEC3")))
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_LOWER"], name="BB lower",
                                 line=dict(width=1, color="#B2BEC3"),
                                 fill="tonexty", fillcolor="rgba(178,190,195,0.15)"))
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df[o], name=o, line=dict(width=1.4)))
fig.update_layout(template=TEMPLATE, height=560, xaxis_rangeslider_visible=False,
                  title=f"{ticker_label(alias)} — price with overlays",
                  legend=dict(orientation="h", y=1.03))
st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------ oscillator panels
panel = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                      subplot_titles=("RSI (14)", "MACD (12/26/9)",
                                      "Stochastic %K/%D", "ADX / DI"))
panel.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI",
                           line=dict(color=ACCENT)), row=1, col=1)
panel.add_hline(y=70, line_dash="dot", line_color=RED, row=1, col=1)
panel.add_hline(y=30, line_dash="dot", line_color=GREEN, row=1, col=1)

panel.add_trace(go.Bar(x=df.index, y=df["MACD_HIST"], name="MACD hist",
                       marker_color="#B2BEC3"), row=2, col=1)
panel.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                           line=dict(color=ACCENT)), row=2, col=1)
panel.add_trace(go.Scatter(x=df.index, y=df["MACD_SIGNAL"], name="Signal",
                           line=dict(color=RED, width=1)), row=2, col=1)

panel.add_trace(go.Scatter(x=df.index, y=df["STOCH_K"], name="%K",
                           line=dict(color=ACCENT)), row=3, col=1)
panel.add_trace(go.Scatter(x=df.index, y=df["STOCH_D"], name="%D",
                           line=dict(color=RED, width=1)), row=3, col=1)

panel.add_trace(go.Scatter(x=df.index, y=df["ADX"], name="ADX",
                           line=dict(color="#2D3436")), row=4, col=1)
panel.add_trace(go.Scatter(x=df.index, y=df["PLUS_DI"], name="+DI",
                           line=dict(color=GREEN, width=1)), row=4, col=1)
panel.add_trace(go.Scatter(x=df.index, y=df["MINUS_DI"], name="-DI",
                           line=dict(color=RED, width=1)), row=4, col=1)
panel.update_layout(template=TEMPLATE, height=900, showlegend=True,
                    legend=dict(orientation="h", y=1.02))
st.plotly_chart(panel, use_container_width=True)

# ------------------------------------------------ volume-based
c1, c2 = st.columns(2)
with c1:
    f = go.Figure(go.Scatter(x=df.index, y=df["OBV"], name="OBV",
                             line=dict(color=ACCENT)))
    f.update_layout(template=TEMPLATE, height=300, title="On-Balance Volume")
    st.plotly_chart(f, use_container_width=True)
with c2:
    f = go.Figure(go.Scatter(x=df.index, y=df["ATR_14"], name="ATR",
                             line=dict(color=RED)))
    f.update_layout(template=TEMPLATE, height=300, title="ATR (14) — volatility")
    st.plotly_chart(f, use_container_width=True)

with st.expander("How to read these indicators"):
    st.markdown("""
- **SMA/EMA** — trend direction; price above a rising 200-day SMA = long-term uptrend.
- **Bollinger Bands** — ±2σ envelope; walks along the upper band signal strong trends, not necessarily reversals.
- **RSI** — momentum; >70 overbought / <30 oversold, but stays pinned high in supercycle phases.
- **MACD** — 12/26 EMA spread vs its 9-day signal; histogram flips often lead trend changes by days.
- **Stochastic** — where today's close sits in the 14-day range.
- **ADX** — trend *strength* (not direction); >25 = trending market, DI lines give direction.
- **OBV** — cumulative signed volume; divergence vs price hints at accumulation/distribution.
- **ATR** — average daily range; memory names run 2-3x the ATR of the S&P 500.
""")
