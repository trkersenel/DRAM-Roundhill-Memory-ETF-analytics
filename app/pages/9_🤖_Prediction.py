import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from utils import (load_processed_csv, load_processed_parquet, page_setup,
                   TEMPLATE, ACCENT, GREEN, RED)

page_setup("Prediction", "🤖")

st.markdown("""
Seven model families forecast the **Memory Proxy Index** (the ETF's long-history
stand-in — see *ETF Analysis*) at three horizons. Models predict **log-returns**,
reconstructed into prices for interpretable metrics, on a strict
**chronological 80/20 split** with a persistence baseline for honesty.
""")

metrics = load_processed_csv("model_metrics.csv")
trend = load_processed_csv("trend_metrics.csv")

tab1, tab2, tab3 = st.tabs(["Next-day price", "Next-week price", "Next-month trend"])

for tab, tag, hfile in ((tab1, "next_day", "predictions_H1.parquet"),
                        (tab2, "next_week", "predictions_H5.parquet")):
    with tab:
        m = metrics[metrics["horizon"] == tag].drop(columns="horizon")
        best = m.loc[m["MAE"].idxmin(), "model"]
        st.dataframe(
            m.style.highlight_min(subset=["MAE", "RMSE", "MAPE_pct"], color="#D5F5E3")
                   .highlight_max(subset=["R2", "dir_accuracy_pct"], color="#D5F5E3")
                   .format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "MAPE_pct": "{:.2f}",
                            "R2": "{:.3f}", "dir_accuracy_pct": "{:.1f}"}),
            use_container_width=True, hide_index=True)
        st.caption(f"Lowest error: **{best}** — but note how close everything is to the "
                   "persistence baseline. Near-random-walk behaviour at short horizons is "
                   "the expected, honest result for liquid assets.")

        preds = load_processed_parquet(hfile)
        models = [c for c in preds.columns if c != "actual"]
        chosen = st.multiselect("Models to plot", models,
                                default=[m_ for m_ in ("RandomForest", "LSTM") if m_ in models],
                                key=f"sel_{tag}")
        window = st.slider("Show last N test days", 60, len(preds), 250, key=f"win_{tag}")
        sub = preds.iloc[-window:]
        fig = go.Figure(go.Scatter(x=sub.index, y=sub["actual"], name="Actual",
                                   line=dict(color="#2D3436", width=2)))
        for mname in chosen:
            fig.add_trace(go.Scatter(x=sub.index, y=sub[mname], name=mname,
                                     line=dict(width=1.2, dash="dot")))
        fig.update_layout(template=TEMPLATE, height=460,
                          title="Actual vs predicted (hold-out period)")
        st.plotly_chart(fig, use_container_width=True)

        if chosen:
            resid = sub["actual"] - sub[chosen[0]]
            c1, c2 = st.columns(2)
            with c1:
                f = px.scatter(x=sub[chosen[0]], y=resid, template=TEMPLATE,
                               labels={"x": f"{chosen[0]} prediction", "y": "residual"},
                               title=f"Residuals — {chosen[0]}")
                f.add_hline(y=0, line_dash="dot")
                f.update_traces(marker=dict(color=ACCENT, size=5, opacity=0.6))
                f.update_layout(height=360)
                st.plotly_chart(f, use_container_width=True)
            with c2:
                f = px.histogram(resid, nbins=40, template=TEMPLATE,
                                 title="Residual distribution")
                f.update_traces(marker_color=ACCENT)
                f.update_layout(height=360, showlegend=False)
                st.plotly_chart(f, use_container_width=True)

with tab3:
    st.dataframe(trend.style.format({"accuracy_pct": "{:.1f}", "f1": "{:.3f}"}),
                 use_container_width=True, hide_index=True)
    st.markdown("""
**Honest finding:** in this test window (an almost uninterrupted memory bull market)
the naive *"always up"* baseline beats every classifier on raw accuracy — the
learned models trade accuracy for the ability to call downturns (higher recall on
the "down" class, reflected in F1). Monthly direction is dominated by regime, and
the 2024-2026 regime was one-way. A model selected on this window would be
dangerously overfit to the upcycle; see *Limitations*.
""")
    tp = load_processed_parquet("trend_predictions.parquet")
    prob_cols = [c for c in tp.columns if c != "actual_up"]
    fig = go.Figure()
    for c in prob_cols:
        fig.add_trace(go.Scatter(x=tp.index, y=tp[c], name=c, line=dict(width=1.2)))
    fig.add_trace(go.Scatter(x=tp.index, y=tp["actual_up"], name="actual (1=up month)",
                             mode="markers", marker=dict(size=4, color="#2D3436")))
    fig.add_hline(y=0.5, line_dash="dot")
    fig.update_layout(template=TEMPLATE, height=420,
                      title="Predicted probability that the next month is up")
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("What drives the forecasts?")
c1, c2 = st.columns(2)
with c1:
    fi = load_processed_csv("feature_importance.csv").head(15).iloc[::-1]
    fig = px.bar(fi, x="importance", y="feature", orientation="h", template=TEMPLATE,
                 title="XGBoost feature importance (next-week model)")
    fig.update_traces(marker_color=ACCENT)
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)
with c2:
    sh = load_processed_csv("shap_summary.csv").head(15).iloc[::-1]
    fig = px.bar(sh, x="mean_abs_shap", y="feature", orientation="h", template=TEMPLATE,
                 title="Mean |SHAP| — impact on predicted return")
    fig.update_traces(marker_color=GREEN)
    fig.update_layout(height=460)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("SHAP beeswarm (last 250 test days)")
sv = load_processed_parquet("shap_values.parquet")
sample = load_processed_parquet("shap_sample.parquet")
top = load_processed_csv("shap_summary.csv").head(10)["feature"].tolist()
rows = []
for feat in top:
    q = sample[feat].rank(pct=True)
    for d in sv.index:
        rows.append({"feature": feat, "shap": sv.loc[d, feat], "feat_pct": q.loc[d]})
bee = pd.DataFrame(rows)
fig = go.Figure()
for i, feat in enumerate(top):
    b = bee[bee["feature"] == feat]
    fig.add_trace(go.Scatter(
        x=b["shap"], y=[i + (hash(str(j)) % 100 - 50) / 300 for j in range(len(b))],
        mode="markers", name=feat, showlegend=False,
        marker=dict(size=5, opacity=0.6, color=b["feat_pct"],
                    colorscale="Viridis", showscale=(i == 0),
                    colorbar=dict(title="feature<br>pct") if i == 0 else None)))
fig.update_layout(template=TEMPLATE, height=480,
                  yaxis=dict(tickvals=list(range(len(top))), ticktext=top),
                  xaxis_title="SHAP value (impact on predicted log-return)",
                  title="SHAP beeswarm — how feature values push predictions")
st.plotly_chart(fig, use_container_width=True)

st.caption("Momentum/mean-reversion features (RSI, Bollinger %B, recent returns) and "
           "cross-asset context (SOXX/NVDA returns) dominate — macro features matter "
           "at the margin. Models and SHAP computed offline by src/models/train_ml.py.")
