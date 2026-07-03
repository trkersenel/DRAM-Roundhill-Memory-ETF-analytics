import pandas as pd
import plotly.express as px
import streamlit as st
from utils import load_processed_csv, page_setup, TEMPLATE

page_setup("News", "📰")

news = load_processed_csv("news_scored.csv", parse_dates=["date"])
news = news.sort_values("date", ascending=False)

st.markdown(f"**{len(news)} headlines** collected from the Yahoo Finance feed "
            "(aggregating Reuters, Bloomberg, CNBC, Barron's, Investing.com and "
            "company wires). The archive grows every pipeline run.")

c1, c2, c3 = st.columns(3)
tickers = c1.multiselect("Ticker", sorted(news["ticker"].unique()))
cats = c2.multiselect("Category", sorted(news["category"].unique()))
sents = c3.multiselect("Sentiment", ["Positive", "Neutral", "Negative"])

f = news.copy()
if tickers:
    f = f[f["ticker"].isin(tickers)]
if cats:
    f = f[f["category"].isin(cats)]
if sents:
    f = f[f["sentiment"].isin(sents)]

st.dataframe(
    f[["date", "ticker", "headline", "source", "category", "sentiment",
       "sentiment_score", "url"]],
    use_container_width=True, hide_index=True,
    column_config={
        "url": st.column_config.LinkColumn("link", display_text="open"),
        "sentiment_score": st.column_config.NumberColumn(format="%.2f"),
        "date": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
    })

st.subheader("News timeline")
tl = f.assign(day=f["date"].dt.date).groupby(["day", "sentiment"]).size().reset_index(name="n")
fig = px.bar(tl, x="day", y="n", color="sentiment", template=TEMPLATE,
             color_discrete_map={"Positive": "#00B894", "Neutral": "#B2BEC3",
                                 "Negative": "#E17055"},
             title="Headline flow by day and sentiment")
fig.update_layout(height=340)
st.plotly_chart(fig, use_container_width=True)

fig = px.histogram(f, x="category", color="sentiment", template=TEMPLATE,
                   color_discrete_map={"Positive": "#00B894", "Neutral": "#B2BEC3",
                                       "Negative": "#E17055"},
                   title="What is the market talking about?")
fig.update_layout(height=340)
st.plotly_chart(fig, use_container_width=True)
