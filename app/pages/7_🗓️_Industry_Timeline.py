import pandas as pd
import plotly.express as px
import streamlit as st
from utils import load_research_csv, page_setup, TEMPLATE

page_setup("Industry Timeline", "🗓️")

tl = load_research_csv("industry_timeline.csv", parse_dates=["date"])
tl["year"] = tl["date"].dt.year

st.markdown("""
A researched timeline of the events that have shaped — and will shape — the memory
industry from the Blackwell announcement (2024) to the Micron New York fabs (2030s).
**Confidence** reflects how firm the date/scope is: *Realized* events already
happened; *High/Medium/Low* are forward-looking with sources listed.
""")

c1, c2 = st.columns(2)
companies = c1.multiselect("Company", sorted(tl["company"].unique()))
cats = c2.multiselect("Category", sorted(tl["category"].unique()))
f = tl.copy()
if companies:
    f = f[f["company"].isin(companies)]
if cats:
    f = f[f["category"].isin(cats)]

conf_colors = {"Realized": "#00B894", "High": "#0984E3",
               "Medium": "#FDCB6E", "Low": "#E17055"}
fig = px.scatter(f, x="date", y="company", color="confidence", text=None,
                 hover_data={"event": True, "expected_impact": True,
                             "source": True, "date": "|%Y-%m"},
                 color_discrete_map=conf_colors, template=TEMPLATE,
                 title="Memory & AI-infrastructure timeline, 2024 → 2032")
fig.update_traces(marker=dict(size=14, line=dict(width=1, color="white")))
fig.add_vline(x=pd.Timestamp.today(), line_dash="dash", line_color="#636E72",
              annotation_text="today")
fig.update_layout(height=520, xaxis_title="", yaxis_title="")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Event cards")
for _, row in f.sort_values("date").iterrows():
    icon = {"Realized": "✅", "High": "🔵", "Medium": "🟡", "Low": "🟠"}[row["confidence"]]
    with st.expander(f"{icon} {row['date'].date()} — **{row['company']}**: {row['event']}"):
        st.markdown(f"""
**What:** {row['description']}

**Expected impact:** {row['expected_impact']}

**Confidence:** {row['confidence']} · **Category:** {row['category']} · **Source:** {row['source']}
""")

st.subheader("The demand backdrop these events feed")
mkt = load_research_csv("ai_memory_market.csv")
fig = px.bar(mkt, x="year", y=["hbm_market_usd_b", "dram_market_usd_b", "nand_market_usd_b"],
             template=TEMPLATE, barmode="group",
             labels={"value": "USD billions", "variable": ""},
             title="Memory market by segment — HBM grows from a rounding error to ~$100B "
                   "(2026+ are analyst-consensus style estimates)")
fig.update_layout(height=420)
st.plotly_chart(fig, use_container_width=True)
st.caption("Estimates compiled from TrendForce, company guidance and press reporting; "
           "see data/research/ai_memory_market.csv for the values and README for sources.")
