"""Central configuration for the DRAM ETF analytics project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_RESEARCH = PROJECT_ROOT / "data" / "research"
FIGURES = PROJECT_ROOT / "reports" / "figures"

# ---------------------------------------------------------------- tickers
TICKERS = {
    "DRAM": "Roundhill Memory ETF",
    "MU": "Micron Technology",
    "NVDA": "NVIDIA",
    "WDC": "Western Digital",
    "SNDK": "SanDisk",
    "005930.KS": "Samsung Electronics",
    "000660.KS": "SK Hynix",
    "SOXX": "iShares Semiconductor ETF",
    "SMH": "VanEck Semiconductor ETF",
    "^IXIC": "NASDAQ Composite",
    "^GSPC": "S&P 500",
    "^TNX": "US 10Y Treasury Yield",
    "DX-Y.NYB": "US Dollar Index",
}

# Clean column-safe aliases used everywhere downstream
ALIASES = {
    "DRAM": "DRAM",
    "MU": "MU",
    "NVDA": "NVDA",
    "WDC": "WDC",
    "SNDK": "SNDK",
    "005930.KS": "SAMSUNG",
    "000660.KS": "SKHYNIX",
    "SOXX": "SOXX",
    "SMH": "SMH",
    "^IXIC": "NASDAQ",
    "^GSPC": "SP500",
    "^TNX": "US10Y",
    "DX-Y.NYB": "DXY",
}

# Constituents of the long-history "Memory Proxy Index" and their weights.
# Weights approximate the DRAM ETF's memory-supplier exposure
# (see data/research/etf_holdings.csv and docs/METHODOLOGY.md).
PROXY_WEIGHTS = {
    "MU": 0.25,
    "SKHYNIX": 0.25,
    "SAMSUNG": 0.20,
    "WDC": 0.15,
    "SNDK": 0.15,  # only trades since Feb-2025; weights renormalised before then
}

HISTORY_START = "2015-01-01"

# ---------------------------------------------------------------- FRED macro series
FRED_SERIES = {
    "FEDFUNDS": "Effective Federal Funds Rate (%)",
    "CPIAUCSL": "CPI, All Urban Consumers (index)",
    "DGS10": "10-Year Treasury Constant Maturity (%)",
    "DGS2": "2-Year Treasury Constant Maturity (%)",
    "T10Y2Y": "10Y-2Y Treasury Spread (%)",
    "DTWEXBGS": "Trade-Weighted USD Index (broad)",
    "IPG3344S": "Industrial Production: Semiconductors & Components (index)",
    "UNRATE": "Unemployment Rate (%)",
}

# ---------------------------------------------------------------- modelling
TARGET_TICKER = "PROXY"      # long-history memory index used for training
LIVE_TICKER = "DRAM"         # the actual ETF, scored over its live window
TEST_FRACTION = 0.2          # chronological hold-out
RANDOM_STATE = 42
