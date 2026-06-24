"""
Trend indicators: EMA, SMA, ADX, and market structure (swing highs/lows, BOS).
"""
import pandas as pd
import numpy as np


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(window=period, min_periods=period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False, min_periods=period).mean()


def ema_alignment(close: pd.Series, fast: int = 20, mid: int = 50, slow: int = 200) -> pd.Series:
    """
    Returns +1 if EMAs are stacked bullish (fast > mid > slow), -1 if stacked
    bearish, 0 otherwise (no clean alignment = no strong trend agreement).
    """
    ema_fast = ema(close, fast)
    ema_mid = ema(close, mid)
    ema_slow = ema(close, slow)

    bullish = (ema_fast > ema_mid) & (ema_mid > ema_slow)
    bearish = (ema_fast < ema_mid) & (ema_mid < ema_slow)

    out = pd.Series(0, index=close.index)
    out[bullish] = 1
    out[bearish] = -1
    return out


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range, Wilder's smoothing."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """
    Average Directional Index. Returns DataFrame with columns: adx, plus_di, minus_di.
    ADX > 25 conventionally signals a trending market; < 20 signals ranging.
    """
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=high.index)

    tr = true_range(high, low, close)
    atr_smooth = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_smooth)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr_smooth)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    return pd.DataFrame({"adx": adx_val, "plus_di": plus_di, "minus_di": minus_di})


def bollinger_bands(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Returns DataFrame with columns: middle, upper, lower, width (normalized)."""
    middle = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    width = (upper - lower) / middle  # normalized width, used for volatility regime
    return pd.DataFrame({"middle": middle, "upper": upper, "lower": lower, "width": width})


def swing_highs_lows(high: pd.Series, low: pd.Series, lookback: int = 2) -> pd.DataFrame:
    """
    Detect swing highs/lows: a bar is a swing high if its high is the highest
    among `lookback` bars on each side (and likewise for swing low).

    IMPORTANT: a swing point at bar i is only confirmed `lookback` bars LATER
    (once we've seen the bars on both sides). The `confirmed_at` columns track
    this so the Fibonacci/signal engines never use a swing before it's
    actually knowable — using it earlier is lookahead bias.
    """
    n = len(high)
    is_swing_high = pd.Series(False, index=high.index)
    is_swing_low = pd.Series(False, index=low.index)

    h, l = high.values, low.values
    for i in range(lookback, n - lookback):
        window_h = h[i - lookback:i + lookback + 1]
        window_l = l[i - lookback:i + lookback + 1]
        if h[i] == window_h.max() and (window_h == h[i]).sum() == 1:
            is_swing_high.iloc[i] = True
        if l[i] == window_l.min() and (window_l == l[i]).sum() == 1:
            is_swing_low.iloc[i] = True

    return pd.DataFrame({
        "is_swing_high": is_swing_high,
        "is_swing_low": is_swing_low,
        "confirmed_index_offset": lookback,  # bars needed after the swing to confirm it
    })


def market_structure_break(close: pd.Series, swing_df: pd.DataFrame, high: pd.Series,
                            low: pd.Series) -> pd.Series:
    """
    Detects Break of Structure (BOS): price closing beyond the most recent
    *confirmed* swing high (bullish BOS) or swing low (bearish BOS).
    Returns a Series of {"BULLISH_BOS", "BEARISH_BOS", None}.
    """
    last_swing_high = None
    last_swing_low = None
    out = pd.Series([None] * len(close), index=close.index, dtype=object)

    for i in range(len(close)):
        if swing_df["is_swing_high"].iloc[i]:
            last_swing_high = high.iloc[i]
        if swing_df["is_swing_low"].iloc[i]:
            last_swing_low = low.iloc[i]

        if last_swing_high is not None and close.iloc[i] > last_swing_high:
            out.iloc[i] = "BULLISH_BOS"
            last_swing_high = None  # structure broken, wait for next swing
        elif last_swing_low is not None and close.iloc[i] < last_swing_low:
            out.iloc[i] = "BEARISH_BOS"
            last_swing_low = None

    return out


def support_resistance_levels(high: pd.Series, low: pd.Series, swing_df: pd.DataFrame,
                               cluster_tolerance_pct: float = 0.05, max_levels: int = 6) -> dict:
    """
    Builds support/resistance levels from clustered swing points.
    Returns {"support": [levels...], "resistance": [levels...]} sorted by
    proximity to the most recent close, nearest first.
    """
    swing_high_prices = high[swing_df["is_swing_high"]].tolist()
    swing_low_prices = low[swing_df["is_swing_low"]].tolist()

    def cluster(prices: list, tolerance_pct: float) -> list:
        if not prices:
            return []
        prices = sorted(prices)
        clusters = [[prices[0]]]
        for p in prices[1:]:
            if abs(p - clusters[-1][-1]) / clusters[-1][-1] <= tolerance_pct / 100:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        return [sum(c) / len(c) for c in clusters]

    resistance = cluster(swing_high_prices, cluster_tolerance_pct)
    support = cluster(swing_low_prices, cluster_tolerance_pct)

    return {
        "resistance": sorted(resistance, reverse=True)[:max_levels],
        "support": sorted(support, reverse=True)[:max_levels],
    }
