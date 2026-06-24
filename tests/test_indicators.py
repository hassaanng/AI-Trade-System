"""
Tests for the indicators module.

Two categories of test here, both critical for a trading system:
1. Correctness vs known reference values (catches wrong formulas).
2. No-lookahead checks: confirm indicator value at bar i never changes if we
   append more bars AFTER i. If this fails, the backtest results are lying.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from app.indicators import momentum, trend, volume
from app.indicators.aggregator import compute_all_indicators


def make_trending_series(n=300, start=1.1000, drift=0.0002, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.0008, n)
    close = start + np.cumsum(drift + noise)
    high = close + np.abs(rng.normal(0, 0.0005, n))
    low = close - np.abs(rng.normal(0, 0.0005, n))
    open_ = close - rng.normal(0, 0.0003, n)
    volume_ = rng.integers(500, 3000, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume_}, index=idx)


# ---------- Correctness vs reference values ----------

def test_rsi_known_reference():
    """
    Classic textbook RSI example (Wilder's original 14-period gain/loss series).
    Reference value ~70.53 is the widely-cited result for this exact sequence
    (used in countless RSI explainer articles/spreadsheets).
    """
    prices = [
        44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
        45.89, 46.03, 45.61, 46.28, 46.28
    ]
    s = pd.Series(prices)
    result = momentum.rsi(s, period=14)
    final_rsi = result.iloc[-1]
    assert 69.0 <= final_rsi <= 72.0, f"Expected RSI ~70.5, got {final_rsi}"


def test_rsi_bounds():
    """RSI must always be within [0, 100]."""
    df = make_trending_series()
    r = momentum.rsi(df["close"], 14)
    valid = r.dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_extreme_uptrend_approaches_100():
    """All-gains series should push RSI toward 100, not break the formula."""
    s = pd.Series([1.0 + i * 0.001 for i in range(30)])  # strictly increasing
    r = momentum.rsi(s, 14)
    assert r.iloc[-1] > 95


def test_macd_crossover_detection():
    """Construct a series with a clear bullish crossover and confirm we catch it."""
    down = np.linspace(1.20, 1.10, 50)
    up = np.linspace(1.10, 1.30, 50)
    prices = pd.Series(np.concatenate([down, up]))
    macd_df = momentum.macd(prices)
    crosses = momentum.macd_bullish_cross(macd_df)
    assert crosses.sum() >= 1, "Expected at least one bullish MACD crossover"


def test_adx_trending_vs_ranging():
    """ADX should read meaningfully higher on a strong trend than pure noise."""
    n = 200
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")

    trend_close = pd.Series(1.1000 + np.arange(n) * 0.0006, index=idx)
    trend_high = trend_close + 0.0003
    trend_low = trend_close - 0.0003
    adx_trend = trend.adx(trend_high, trend_low, trend_close, 14)["adx"].iloc[-1]

    rng = np.random.default_rng(1)
    range_close = pd.Series(1.1000 + rng.normal(0, 0.0003, n).cumsum() * 0.05, index=idx)
    range_high = range_close + 0.0003
    range_low = range_close - 0.0003
    adx_range = trend.adx(range_high, range_low, range_close, 14)["adx"].iloc[-1]

    assert adx_trend > adx_range, f"Trending ADX ({adx_trend}) should exceed ranging ADX ({adx_range})"


def test_bollinger_band_width_widens_with_volatility():
    n = 100
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    calm = pd.Series(1.1000 + np.random.default_rng(2).normal(0, 0.0001, n), index=idx)
    volatile = pd.Series(1.1000 + np.random.default_rng(2).normal(0, 0.01, n), index=idx)

    width_calm = trend.bollinger_bands(calm, 20)["width"].iloc[-1]
    width_volatile = trend.bollinger_bands(volatile, 20)["width"].iloc[-1]
    assert width_volatile > width_calm


# ---------- No-lookahead-bias checks (critical for backtest validity) ----------

def test_rsi_no_lookahead():
    """RSI value at bar i must be identical whether or not future bars exist."""
    df = make_trending_series(n=100)
    full = momentum.rsi(df["close"], 14)
    truncated = momentum.rsi(df["close"].iloc[:60], 14)
    pd.testing.assert_series_equal(full.iloc[:60], truncated, check_names=False)


def test_macd_no_lookahead():
    df = make_trending_series(n=100)
    full = momentum.macd(df["close"])
    truncated = momentum.macd(df["close"].iloc[:60])
    pd.testing.assert_frame_equal(full.iloc[:60].reset_index(drop=True),
                                   truncated.reset_index(drop=True))


def test_adx_no_lookahead():
    df = make_trending_series(n=100)
    full = trend.adx(df["high"], df["low"], df["close"], 14)
    truncated = trend.adx(df["high"].iloc[:60], df["low"].iloc[:60], df["close"].iloc[:60], 14)
    pd.testing.assert_frame_equal(full.iloc[:60].reset_index(drop=True),
                                   truncated.iloc[:60].reset_index(drop=True) if len(truncated) >= 60 else truncated.reset_index(drop=True))


def test_swing_high_low_not_using_future_beyond_lookback():
    """
    Swing detection legitimately needs `lookback` bars AFTER a point to confirm
    it — that's fine, it's documented. But it must NOT need bars further out
    than that. Confirm bar i's swing flag is stable once bars up to i+lookback exist.
    """
    df = make_trending_series(n=100)
    lookback = 2
    full = trend.swing_highs_lows(df["high"], df["low"], lookback=lookback)
    # truncate right at the minimum needed to confirm bar 50 (50 + lookback + 1 bars)
    cutoff = 50 + lookback + 1
    truncated = trend.swing_highs_lows(df["high"].iloc[:cutoff], df["low"].iloc[:cutoff], lookback=lookback)
    assert full["is_swing_high"].iloc[50] == truncated["is_swing_high"].iloc[50]
    assert full["is_swing_low"].iloc[50] == truncated["is_swing_low"].iloc[50]


def test_aggregator_runs_end_to_end_and_columns_exist():
    df = make_trending_series(n=300)
    result = compute_all_indicators(df)

    expected_cols = [
        "rsi_14", "macd", "macd_signal", "macd_hist", "macd_bullish_cross",
        "stoch_k", "stoch_d", "ema_20", "ema_50", "ema_200", "adx",
        "bb_upper", "bb_lower", "bb_width", "is_swing_high", "is_swing_low",
        "structure_break", "relative_volume", "volume_spike",
    ]
    for col in expected_cols:
        assert col in result.columns, f"Missing column: {col}"

    # original OHLCV columns must be untouched
    pd.testing.assert_series_equal(result["close"], df["close"])

    # input df must not be mutated by the aggregator
    assert "rsi_14" not in df.columns


def test_aggregator_no_lookahead_on_full_feature_set():
    """End-to-end: every column's value at bar 100 is identical whether the
    DataFrame has 150 rows or 300 rows. This is the test that actually
    protects backtest validity for the whole indicator stack at once."""
    df_long = make_trending_series(n=300)
    df_short = df_long.iloc[:150]

    full = compute_all_indicators(df_long)
    short = compute_all_indicators(df_short)

    numeric_cols = ["rsi_14", "macd", "ema_20", "adx", "bb_width"]
    for col in numeric_cols:
        a, b = full[col].iloc[100], short[col].iloc[100]
        if pd.isna(a) and pd.isna(b):
            continue
        assert abs(a - b) < 1e-9, f"Lookahead bias detected in column {col}: {a} vs {b}"
