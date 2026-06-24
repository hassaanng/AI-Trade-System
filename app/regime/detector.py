"""
Market regime detection engine. Classifies the current market into one of
six states using ADX, ATR, EMA bias, volatility percentile, and Bollinger
Band width — all already-computed indicator columns, so this module is a
pure classifier over `compute_all_indicators` output, nothing new to
backtest-corrupt with lookahead.
"""
from dataclasses import dataclass
from typing import Literal, Optional
import pandas as pd
import numpy as np

from app.core.json_safety import to_json_safe

Regime = Literal[
    "STRONG_UPTREND", "UPTREND", "WEAK_TREND",
    "RANGING", "DOWNTREND", "STRONG_DOWNTREND",
]


@dataclass
class RegimeClassification:
    regime: Regime
    adx: float
    atr: float
    bollinger_width: float
    ema_bias: float  # -1..1, continuous directional lean from EMA stack
    volatility_percentile: float  # 0-100, this bar's ATR percentile vs trailing window
    raw_features: dict


def _ema_bias(row) -> float:
    """
    Continuous bias rather than the discrete +1/0/-1 from ema_alignment:
    how far price sits from EMA50 relative to ATR, sign-adjusted by EMA
    ordering. Used only for regime classification nuance, not as a signal
    condition (that lives in app/signals/engine.py already).
    """
    ema20, ema50, ema200 = row.get("ema_20"), row.get("ema_50"), row.get("ema_200")
    atr = row.get("atr_14")
    if any(pd.isna(v) for v in [ema20, ema50, ema200, atr]) or atr == 0:
        return 0.0
    spread = (ema20 - ema200) / atr
    return float(np.clip(spread / 5.0, -1.0, 1.0))  # normalize roughly into [-1, 1]


def _volatility_percentile(atr_series: pd.Series, lookback: int = 100) -> pd.Series:
    """Rolling percentile rank of each bar's ATR within the trailing `lookback`
    bars. Uses only past+current data per bar (rolling window, no lookahead)."""
    def pct_rank(window):
        if len(window) < 2 or pd.isna(window.iloc[-1]):
            return np.nan
        return (window.rank(pct=True).iloc[-1]) * 100

    return atr_series.rolling(window=lookback, min_periods=min(20, lookback)).apply(pct_rank, raw=False)


def classify_regime(
    df_with_indicators: pd.DataFrame,
    adx_strong_threshold: float = 35.0,
    adx_trend_threshold: float = 25.0,
    adx_weak_threshold: float = 18.0,
    volatility_lookback: int = 100,
) -> RegimeClassification:
    """
    Classifies the LATEST bar's regime. df_with_indicators must already have
    adx, atr_14, ema_alignment, ema_20/50/200, bb_width computed.
    """
    if df_with_indicators.empty:
        raise ValueError("Cannot classify regime on empty DataFrame")

    row = df_with_indicators.iloc[-1]
    adx = row.get("adx")
    atr = row.get("atr_14")
    bb_width = row.get("bb_width")
    ema_alignment = row.get("ema_alignment")

    if pd.isna(adx) or pd.isna(atr):
        # not enough warmup data yet — default to the most conservative regime
        return RegimeClassification(
            regime="RANGING", adx=0.0, atr=0.0, bollinger_width=0.0,
            ema_bias=0.0, volatility_percentile=50.0, raw_features={"insufficient_data": True},
        )

    vol_pct_series = _volatility_percentile(df_with_indicators["atr_14"], volatility_lookback)
    vol_percentile = vol_pct_series.iloc[-1]
    vol_percentile = 50.0 if pd.isna(vol_percentile) else float(vol_percentile)

    bias = _ema_bias(row)

    # Classification logic: ADX gates trend strength, EMA alignment gates direction.
    if adx >= adx_trend_threshold:
        if ema_alignment == 1:
            regime: Regime = "STRONG_UPTREND" if adx >= adx_strong_threshold else "UPTREND"
        elif ema_alignment == -1:
            regime = "STRONG_DOWNTREND" if adx >= adx_strong_threshold else "DOWNTREND"
        else:
            # high ADX but EMAs not cleanly stacked — directional movement
            # without a clean trend structure; treat as weak trend rather
            # than mislabeling it strongly trending in either direction
            regime = "WEAK_TREND"
    elif adx >= adx_weak_threshold:
        regime = "WEAK_TREND"
    else:
        regime = "RANGING"

    return RegimeClassification(
        regime=regime,
        adx=float(adx),
        atr=float(atr),
        bollinger_width=float(bb_width) if not pd.isna(bb_width) else 0.0,
        ema_bias=bias,
        volatility_percentile=vol_percentile,
        raw_features={
            # See app/core/json_safety.py for why this conversion is
            # necessary: values read straight from a pandas row come back
            # as numpy scalar types that are NOT recognized by Python's
            # built-in JSON encoder, and would crash saving this dict to
            # the database's JSON column on essentially every regime
            # snapshot if left unconverted.
            "ema_alignment": to_json_safe(row.get("ema_alignment")),
            "rsi_14": to_json_safe(row.get("rsi_14")),
            "plus_di": to_json_safe(row.get("plus_di")),
            "minus_di": to_json_safe(row.get("minus_di")),
        },
    )


def classify_regime_series(
    df_with_indicators: pd.DataFrame,
    adx_strong_threshold: float = 35.0,
    adx_trend_threshold: float = 25.0,
    adx_weak_threshold: float = 18.0,
    volatility_lookback: int = 100,
) -> pd.Series:
    """
    Vectorized version: classifies EVERY bar (not just the latest), used by
    the backtester / ML feature pipeline to get a regime label per historical
    bar rather than re-running classify_regime() in a slow per-row Python loop.
    """
    adx = df_with_indicators["adx"]
    ema_alignment = df_with_indicators["ema_alignment"]
    vol_pct = _volatility_percentile(df_with_indicators["atr_14"], volatility_lookback)

    regime = pd.Series("RANGING", index=df_with_indicators.index, dtype=object)

    trend_mask = adx >= adx_trend_threshold
    weak_mask = (~trend_mask) & (adx >= adx_weak_threshold)

    strong_up = trend_mask & (ema_alignment == 1) & (adx >= adx_strong_threshold)
    up = trend_mask & (ema_alignment == 1) & (adx < adx_strong_threshold)
    strong_down = trend_mask & (ema_alignment == -1) & (adx >= adx_strong_threshold)
    down = trend_mask & (ema_alignment == -1) & (adx < adx_strong_threshold)
    trend_no_align = trend_mask & (ema_alignment == 0)

    regime[weak_mask | trend_no_align] = "WEAK_TREND"
    regime[strong_up] = "STRONG_UPTREND"
    regime[up] = "UPTREND"
    regime[strong_down] = "STRONG_DOWNTREND"
    regime[down] = "DOWNTREND"
    # everything else (adx < adx_weak_threshold) stays "RANGING" (the default)

    regime[adx.isna()] = "RANGING"  # warmup period default

    return regime
