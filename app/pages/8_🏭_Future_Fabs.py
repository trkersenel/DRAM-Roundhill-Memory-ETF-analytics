import plotly.express as px
import streamlit as st
from utils import load_research_csv, page_setup, TEMPLATE

page_setup("Future Fabs", "🏭")

fabs = load_research_csv("fabs.csv")

st.markdown("""
**Supply is built years in advance.** Every dot below is a fab (or packaging plant)
relevant to the memory / AI-compute supply chain. New capacity between 2026 and 2033
is the key *bear* variable for memory prices: when these fabs ramp faster than AI
demand grows, oversupply returns — that is how every previous memory downcycle started.
""")

status = st.multiselect("Status", sorted(fabs["status"].unique()),
                        default=sorted(fabs["status"].unique()))
f = fabs[fabs["status"].isin(status)]

fig = px.scatter_geo(
    f, lat="lat", lon="lon", color="status", size="investment_usd_b",
    hover_name="fab",
    hover_data={"company": True, "type": True, "year_operational": True,
                "investment_usd_b": ":.1f", "note": True, "lat": False, "lon": False},
    color_discrete_map={"Operational": "#00B894", "Under construction": "#0984E3",
                        "Planned": "#E17055"},
    projection="natural earth", template=TEMPLATE,
    title="World map of memory & leading-edge fabs (bubble = investment, $B)")
fig.update_layout(height=560, legend=dict(orientation="h", y=0.02))
st.plotly_chart(fig, use_container_width=True)

c1, c2 = st.columns(2)
with c1:
    by_co = (f.groupby(["company", "status"])["investment_usd_b"].sum()
              .reset_index())
    fig = px.bar(by_co, x="investment_usd_b", y="company", color="status",
                 orientation="h", template=TEMPLATE,
                 color_discrete_map={"Operational": "#00B894",
                                     "Under construction": "#0984E3",
                                     "Planned": "#E17055"},
                 title="Capex by company and status ($B)",
                 labels={"investment_usd_b": "$B", "company": ""})
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)
with c2:
    coming = fabs[fabs["status"] != "Operational"].sort_values("year_operational")
    fig = px.scatter(coming, x="year_operational", y="company",
                     size="investment_usd_b", color="type", template=TEMPLATE,
                     hover_name="fab", title="When does new capacity arrive?",
                     labels={"year_operational": "target year", "company": ""})
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Fab database")
st.dataframe(fabs.drop(columns=["lat", "lon"]), use_container_width=True, hide_index=True)

st.markdown("""
### How to read this for the DRAM ETF

- **2026-2027:** SK Hynix M15X + Yongin Fab 1 and Micron Boise ID1 ramp — mostly
  absorbed by HBM demand (HBM wafers eat ~3x standard-DRAM capacity, so headline
  bit growth stays low). *Supportive of prices.*
- **2028-2030:** SK Hynix Indiana packaging, Micron ID2, Samsung Yongin — the first
  window where supply could catch up. Watch capex discipline in earnings calls.
- **2030s:** Micron New York + Samsung/SK Hynix mega-clusters are demand bets on the
  2030s AI economy. Their pace is adjustable — the companies throttle construction
  to the cycle (Micron already slipped NY by ~2 years).
- **Concentration risk:** the map also shows *where* the ETF's cash flows are made —
  overwhelmingly South Korea, plus fault-line-adjacent Taiwan and Japan. Geopolitics
  and earthquakes are structural risk factors (see Risk Analysis).
""")
