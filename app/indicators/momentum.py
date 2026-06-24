"""
Momentum & oscillator indicators: RSI, MACD, Stochastic.

Design rule (applies to every indicator in this package):
Every function takes a pandas Series/DataFrame ordered oldest -> newest and
returns values using ONLY data up to and including that row's index — never
future rows. This is what prevents lookahead bias from creeping into
backtests. If you ever extend these, preserve that property.
"""
import pandas as pd
import numpy as np


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index using Wilder's original method:
    - The first average gain/loss is a SIMPLE average of the first `period` deltas.
    - Every subsequent average is Wilder-smoothed: avg = (prev_avg*(period-1) + new) / period.

    This matters: pandas' `.ewm(adjust=False)` applies exponential weighting
    starting from the very first observation, which does NOT match this seeding
    and produces values that diverge from what every charting platform
    (MT4/5, TradingView, Bloomberg) displays — sometimes by 15-20 RSI points
    in the first several bars after warm-up. Matching the standard exactly
    here is what makes our RSI comparable to how the rest of the world reads
    overbought/oversold levels.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    n = len(close)
    avg_gain = pd.Series(np.nan, index=close.index, dtype=float)
    avg_loss = pd.Series(np.nan, index=close.index, dtype=float)

    if n <= period:
        return pd.Series(np.nan, index=close.index)

    # seed: simple average of the first `period` deltas (positions 1..period)
    avg_gain.iloc[period] = gain.iloc[1:period + 1].mean()
    avg_loss.iloc[period] = loss.iloc[1:period + 1].mean()

    g = gain.to_numpy(copy=True)
    l = loss.to_numpy(copy=True)
    ag = avg_gain.to_numpy(copy=True)
    al = avg_loss.to_numpy(copy=True)
    for i in range(period + 1, n):
        ag[i] = (ag[i - 1] * (period - 1) + g[i]) / period
        al[i] = (al[i - 1] * (period - 1) + l[i]) / period

    avg_gain = pd.Series(ag, index=close.index)
    avg_loss = pd.Series(al, index=close.index)

    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.where(avg_loss != 0, 100.0)  # avoid div-by-zero -> RSI=100 when no losses
    out = out.where(avg_gain.notna())  # NaN before warm-up, matching other indicators' convention
    return out


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Returns DataFrame with columns: macd, signal, histogram."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "signal": signal_line, "histogram": histogram})


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                k_period: int = 14, d_period: int = 3, smooth_k: int = 3) -> pd.DataFrame:
    """Returns DataFrame with columns: %K (smoothed), %D."""
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()

    raw_k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    k = raw_k.rolling(window=smooth_k, min_periods=smooth_k).mean()
    d = k.rolling(window=d_period, min_periods=d_period).mean()

    return pd.DataFrame({"k": k, "d": d})


def macd_bullish_cross(macd_df: pd.DataFrame) -> pd.Series:
    """True on the bar where MACD line crosses above signal line."""
    macd_line, signal_line = macd_df["macd"], macd_df["signal"]
    prev_below = macd_line.shift(1) <= signal_line.shift(1)
    now_above = macd_line > signal_line
    return (prev_below & now_above).fillna(False)


def macd_bearish_cross(macd_df: pd.DataFrame) -> pd.Series:
    macd_line, signal_line = macd_df["macd"], macd_df["signal"]
    prev_above = macd_line.shift(1) >= signal_line.shift(1)
    now_below = macd_line < signal_line
    return (prev_above & now_below).fillna(False)
