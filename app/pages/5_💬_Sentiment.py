import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from utils import (load_close_matrix, load_processed_csv, page_setup,
                   TEMPLATE, GREEN, RED, ACCENT)

page_setup("Sentiment", "💬")

news = load_processed_csv("news_scored.csv", parse_dates=["date"])
daily = load_processed_csv("daily_sentiment.csv", parse_dates=["day"], index_col="day")
matrix = load_close_matrix()

c1, c2, c3 = st.columns(3)
c1.metric("Avg sentiment score", f"{news['sentiment_score'].mean():+.2f}",
          help="VADER compound score in [-1, 1], augmented with a memory-industry lexicon")
c2.metric("Positive share", f"{(news['sentiment']=='Positive').mean()*100:.0f}%")
c3.metric("Negative share", f"{(news['sentiment']=='Negative').mean()*100:.0f}%")

left, right = st.columns(2)
with left:
    fig = px.histogram(news, x="sentiment_score", nbins=30, template=TEMPLATE,
                       title="Distribution of headline sentiment scores")
    fig.update_traces(marker_color=ACCENT)
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)
with right:
    by_ticker = (news.groupby("ticker")["sentiment_score"].mean()
                     .sort_values())
    fig = px.bar(x=by_ticker.values, y=by_ticker.index, orientation="h",
                 template=TEMPLATE, title="Average sentiment by ticker",
                 labels={"x": "avg score", "y": ""})
    fig.update_traces(marker_color=[RED if v < 0 else GREEN for v in by_ticker.values])
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Sentiment vs DRAM price")
dram = matrix["DRAM"].dropna()
overlap = daily.reindex(pd.date_range(dram.index[0], dram.index[-1]))
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(go.Scatter(x=dram.index, y=dram, name="DRAM close",
                         line=dict(color=ACCENT, width=2)))
fig.add_trace(go.Bar(x=overlap.index, y=overlap["avg_sentiment"],
                     name="daily avg sentiment",
                     marker_color=[RED if v < 0 else GREEN
                                   for v in overlap["avg_sentiment"].fillna(0)]),
              secondary_y=True)
fig.update_layout(template=TEMPLATE, height=460,
                  title="Headline sentiment against the ETF price (live window)")
fig.update_yaxes(title_text="DRAM ($)", secondary_y=False)
fig.update_yaxes(title_text="sentiment", secondary_y=True, range=[-1, 1])
st.plotly_chart(fig, use_container_width=True)

st.markdown("""
### How news sentiment transmits into the ETF

**Positive memory news → DRAM up.** Headlines about HBM being *sold out*, DRAM
*contract price hikes*, or hyperscaler *capex raises* imply higher revenue per wafer
for SK Hynix / Samsung / Micron — ~50% of the fund. The event study on the *Risk
Analysis* page quantifies this: on Micron's largest positive shock days the whole
memory basket rallies in sympathy ~99% of the time.

**Negative semiconductor news → DRAM down, with leverage.** Export-control
headlines, tariff threats, or a *guidance miss* compress the cycle expectations
that memory valuations are built on. Because memory is the highest-beta corner of
semis (proxy beta ≈ 0.9 vs S&P, but ~1.5x SOXX beta in drawdowns), negative
industry tape typically hits DRAM harder than diversified chip ETFs.

**Caveats.** The live news archive here is short (it accumulates from the fetch
date forward), sentiment is lexicon-based rather than an LLM/FinBERT classifier,
and daily average sentiment on ~10-70 headlines is noisy. See *Limitations* in the
About page.
""")
