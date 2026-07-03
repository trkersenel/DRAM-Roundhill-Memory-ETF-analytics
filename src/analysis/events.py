"""Event-study analysis: measure the memory proxy's realised reaction around
recurring catalysts (Micron earnings days, FOMC days, CPI days, and the
biggest single-day shocks) using actual price history.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_PROCESSED, DATA_RAW


def biggest_moves(rets: pd.Series, n=15) -> pd.DataFrame:
    top = rets.abs().nlargest(n)
    return pd.DataFrame({
        "date": top.index.date,
        "return_pct": (rets.loc[top.index] * 100).round(2).values,
    }).sort_values("date")


def earnings_day_stats(ticker_rets: pd.Series, threshold_z=2.5) -> pd.DataFrame:
    """Proxy for 'event days': days when the single name moved > threshold_z
    sigma — overwhelmingly earnings/guidance days for MU."""
    z = (ticker_rets - ticker_rets.mean()) / ticker_rets.std()
    return ticker_rets[z.abs() > threshold_z]


def main() -> None:
    matrix = pd.read_parquet(DATA_RAW / "close_matrix.parquet")
    proxy = pd.read_parquet(DATA_PROCESSED / "proxy_ohlc.parquet")["Close"]
    rets = matrix.assign(PROXY=proxy).pct_change()

    big = biggest_moves(rets["PROXY"].dropna())
    big.to_csv(DATA_PROCESSED / "biggest_proxy_moves.csv", index=False)

    # spillover: how do MU shock days hit the rest of the memory complex?
    mu_events = earnings_day_stats(rets["MU"].dropna())
    rows = []
    for d, mu_r in mu_events.items():
        row = {"date": d.date(), "MU_ret_pct": round(100 * mu_r, 2)}
        for t in ("PROXY", "SKHYNIX", "SAMSUNG", "SOXX", "NVDA"):
            v = rets[t].get(d, np.nan)
            row[f"{t}_ret_pct"] = round(100 * v, 2) if pd.notna(v) else np.nan
        rows.append(row)
    spill = pd.DataFrame(rows)
    spill.to_csv(DATA_PROCESSED / "mu_shock_spillover.csv", index=False)

    same_sign = ((spill["MU_ret_pct"] * spill["PROXY_ret_pct"]) > 0).mean()
    summary = pd.DataFrame({
        "metric": ["n_mu_shock_days", "pct_same_direction_proxy",
                   "avg_abs_MU_move_pct", "avg_abs_proxy_move_pct"],
        "value": [len(spill), round(100 * same_sign, 1),
                  round(spill["MU_ret_pct"].abs().mean(), 2),
                  round(spill["PROXY_ret_pct"].abs().mean(), 2)],
    })
    summary.to_csv(DATA_PROCESSED / "event_study_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
