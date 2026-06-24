"""
Volume analysis. Note: spot forex has no centralized volume — broker-reported
"volume" (e.g. Capital.com's lastTradedVolume) is a tick/activity proxy, not
true exchange-traded volume. Treat conclusions from this module as
directional, not exact.
"""
import pandas as pd


def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
    return volume.rolling(window=period, min_periods=period).mean()


def relative_volume(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume vs its rolling average. >1.5 often flags a breakout candle."""
    avg = volume_sma(volume, period)
    return volume / avg.replace(0, pd.NA)


def volume_spike(volume: pd.Series, period: int = 20, threshold: float = 2.0) -> pd.Series:
    rel = relative_volume(volume, period)
    return (rel >= threshold).fillna(False)
