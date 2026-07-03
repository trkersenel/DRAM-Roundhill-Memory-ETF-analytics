"""Download macro-economic series from FRED (no API key needed via
pandas-datareader) and derive YoY inflation from CPI.

Output: data/raw/macro.parquet (daily index, forward-filled monthly series).
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
import pandas_datareader.data as web

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_RAW, FRED_SERIES

# One extra year before the market-history window so YoY transforms
# (e.g. CPI inflation) are defined from the first modelling date.
MACRO_START = "2014-01-01"

warnings.filterwarnings("ignore")


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for series, name in FRED_SERIES.items():
        s = web.DataReader(series, "fred", start=MACRO_START)
        frames.append(s)
        print(f"  {series:10s} {len(s):5d} obs  ({name})")
    macro = pd.concat(frames, axis=1)
    # YoY inflation must be computed on the monthly CPI series itself,
    # not on the merged (daily-frequency) frame.
    cpi = macro["CPIAUCSL"].dropna()
    macro["INFLATION_YOY"] = (cpi.pct_change(12) * 100).reindex(macro.index)
    macro = macro.resample("D").ffill()
    macro.to_parquet(DATA_RAW / "macro.parquet")
    print(f"macro: {macro.shape[0]} rows x {macro.shape[1]} series")


if __name__ == "__main__":
    main()
