"""
Aggregator: takes a raw OHLCV DataFrame and attaches every indicator as columns.
This is the single entry point the signal engine, regime detector, and ML
feature pipeline all call — so indicator definitions live in exactly one place.
"""
import pandas as pd
from app.indicators import momentum, trend, volume


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must have columns: open, high, low, close, volume (sorted oldest->newest).
    Returns a new DataFrame with all indicator columns appended.
    Does not mutate the input.
    """
    out = df.copy()

    out["rsi_14"] = momentum.rsi(out["close"], 14)

    macd_df = momentum.macd(out["close"])
    out["macd"] = macd_df["macd"]
    out["macd_signal"] = macd_df["signal"]
    out["macd_hist"] = macd_df["histogram"]
    out["macd_bullish_cross"] = momentum.macd_bullish_cross(macd_df)
    out["macd_bearish_cross"] = momentum.macd_bearish_cross(macd_df)

    stoch_df = momentum.stochastic(out["high"], out["low"], out["close"])
    out["stoch_k"] = stoch_df["k"]
    out["stoch_d"] = stoch_df["d"]

    out["ema_20"] = trend.ema(out["close"], 20)
    out["ema_50"] = trend.ema(out["close"], 50)
    out["ema_200"] = trend.ema(out["close"], 200)
    out["sma_20"] = trend.sma(out["close"], 20)
    out["ema_alignment"] = trend.ema_alignment(out["close"])

    out["atr_14"] = trend.atr(out["high"], out["low"], out["close"], 14)

    adx_df = trend.adx(out["high"], out["low"], out["close"], 14)
    out["adx"] = adx_df["adx"]
    out["plus_di"] = adx_df["plus_di"]
    out["minus_di"] = adx_df["minus_di"]

    bb_df = trend.bollinger_bands(out["close"], 20, 2.0)
    out["bb_middle"] = bb_df["middle"]
    out["bb_upper"] = bb_df["upper"]
    out["bb_lower"] = bb_df["lower"]
    out["bb_width"] = bb_df["width"]

    swing_df = trend.swing_highs_lows(out["high"], out["low"], lookback=2)
    out["is_swing_high"] = swing_df["is_swing_high"]
    out["is_swing_low"] = swing_df["is_swing_low"]
    out["structure_break"] = trend.market_structure_break(out["close"], swing_df, out["high"], out["low"])

    out["volume_sma_20"] = volume.volume_sma(out["volume"], 20)
    out["relative_volume"] = volume.relative_volume(out["volume"], 20)
    out["volume_spike"] = volume.volume_spike(out["volume"], 20, 2.0)

    return out


def get_support_resistance(df_with_indicators: pd.DataFrame, cluster_tolerance_pct: float = 0.05) -> dict:
    swing_df = df_with_indicators[["is_swing_high", "is_swing_low"]]
    return trend.support_resistance_levels(
        df_with_indicators["high"], df_with_indicators["low"], swing_df, cluster_tolerance_pct
    )
