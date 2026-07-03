"""Shared loaders and chart helpers for the Streamlit dashboard."""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config import DATA_PROCESSED, DATA_RAW, DATA_RESEARCH, TICKERS, ALIASES  # noqa: E402

ACCENT = "#6C5CE7"
GREEN, RED = "#00B894", "#E17055"
TEMPLATE = "plotly_white"


def page_setup(title: str, icon: str = "📈") -> None:
    st.set_page_config(page_title=f"{title} · DRAM ETF Research",
                       page_icon=icon, layout="wide")
    st.title(f"{icon} {title}")


@st.cache_data(ttl=3600)
def load_close_matrix() -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW / "close_matrix.parquet")


@st.cache_data(ttl=3600)
def load_ohlc(alias: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW / f"{alias}.parquet")


@st.cache_data(ttl=3600)
def load_indicators(alias: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / f"indicators_{alias}.parquet")


@st.cache_data(ttl=3600)
def load_proxy() -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / "proxy_ohlc.parquet")


@st.cache_data(ttl=3600)
def load_macro() -> pd.DataFrame:
    return pd.read_parquet(DATA_RAW / "macro.parquet")


@st.cache_data(ttl=3600)
def load_processed_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / name, **kw)


@st.cache_data(ttl=3600)
def load_research_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(DATA_RESEARCH / name, **kw)


@st.cache_data(ttl=3600)
def load_processed_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / name)


@st.cache_data(ttl=3600)
def proxy_validation() -> dict:
    return json.loads((DATA_PROCESSED / "proxy_validation.json").read_text())


def candlestick(df: pd.DataFrame, title: str, overlays: dict | None = None) -> go.Figure:
    fig = go.Figure(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
        increasing_line_color=GREEN, decreasing_line_color=RED))
    for name, series in (overlays or {}).items():
        fig.add_trace(go.Scatter(x=series.index, y=series, name=name,
                                 line=dict(width=1.4)))
    fig.update_layout(template=TEMPLATE, title=title, height=520,
                      xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.02))
    return fig


def line(series_map: dict, title: str, ytitle: str = "", height=420,
         normalize: bool = False) -> go.Figure:
    fig = go.Figure()
    for name, s in series_map.items():
        s = s.dropna()
        if normalize and len(s):
            s = 100 * s / s.iloc[0]
        fig.add_trace(go.Scatter(x=s.index, y=s, name=name, line=dict(width=1.6)))
    fig.update_layout(template=TEMPLATE, title=title, height=height,
                      yaxis_title=ytitle, legend=dict(orientation="h", y=1.05))
    return fig


def ticker_label(alias: str) -> str:
    inv = {v: k for k, v in ALIASES.items()}
    raw = inv.get(alias, alias)
    return f"{alias} — {TICKERS.get(raw, alias)}"
