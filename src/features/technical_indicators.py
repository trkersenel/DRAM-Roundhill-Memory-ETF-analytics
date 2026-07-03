"""Technical indicator library (pure pandas/numpy, no TA-Lib dependency).

All functions take an OHLCV DataFrame with columns Open/High/Low/Close/Volume
and return Series/DataFrames aligned to its index.
"""
import numpy as np
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def macd(close: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({
        "MACD": macd_line,
        "MACD_SIGNAL": signal_line,
        "MACD_HIST": macd_line - signal_line,
    })


def rsi(close: pd.Series, window=14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def bollinger(close: pd.Series, window=20, n_std=2.0) -> pd.DataFrame:
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper, lower = mid + n_std * std, mid - n_std * std
    return pd.DataFrame({
        "BB_MID": mid, "BB_UPPER": upper, "BB_LOWER": lower,
        "BB_PCT": (close - lower) / (upper - lower),
        "BB_WIDTH": (upper - lower) / mid,
    })


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift()
    return pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(df: pd.DataFrame, window=14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / window, adjust=False).mean()


def vwap(df: pd.DataFrame, window=20) -> pd.Series:
    """Rolling VWAP (daily bars have no intraday reset, so use a window)."""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    pv = (typical * df["Volume"]).rolling(window).sum()
    return pv / df["Volume"].rolling(window).sum()


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def momentum(close: pd.Series, window=10) -> pd.Series:
    return close.pct_change(window)


def adx(df: pd.DataFrame, window=14) -> pd.DataFrame:
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr_s = true_range(df).ewm(alpha=1 / window, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / window, adjust=False).mean() / tr_s
    minus_di = 100 * minus_dm.ewm(alpha=1 / window, adjust=False).mean() / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return pd.DataFrame({
        "ADX": dx.ewm(alpha=1 / window, adjust=False).mean(),
        "PLUS_DI": plus_di, "MINUS_DI": minus_di,
    })


def stochastic(df: pd.DataFrame, k_window=14, d_window=3) -> pd.DataFrame:
    low_min = df["Low"].rolling(k_window).min()
    high_max = df["High"].rolling(k_window).max()
    k = 100 * (df["Close"] - low_min) / (high_max - low_min)
    return pd.DataFrame({"STOCH_K": k, "STOCH_D": k.rolling(d_window).mean()})


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the full indicator set to an OHLCV frame."""
    out = df.copy()
    close = out["Close"]
    for w in (10, 20, 50, 200):
        out[f"SMA_{w}"] = sma(close, w)
    for s in (12, 26, 50):
        out[f"EMA_{s}"] = ema(close, s)
    out = out.join(macd(close))
    out["RSI_14"] = rsi(close)
    out = out.join(bollinger(close))
    out["ATR_14"] = atr(out)
    out["VWAP_20"] = vwap(out)
    out["OBV"] = obv(out)
    out["MOM_10"] = momentum(close, 10)
    out = out.join(adx(out))
    out = out.join(stochastic(out))
    return out
