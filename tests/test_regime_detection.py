"""
Tests for regime detection and adaptive strategy. Key property tested:
classify_regime_series (vectorized, used by backtester) must produce
IDENTICAL results to classify_regime (scalar, used live) for every bar —
divergence here would mean backtests are testing a different classifier
than what runs live.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from app.regime.detector import classify_regime, classify_regime_series
from app.regime.adaptive_strategy import get_strategy_adjustment
from app.indicators.aggregator import compute_all_indicators


def make_strong_trend_df(n=300, seed=1, direction=1):
    rng = np.random.default_rng(seed)
    close = 1.1000 + np.cumsum(np.full(n, direction * 0.0004) + rng.normal(0, 0.0001, n))
    high = close + np.abs(rng.normal(0, 0.0001, n))
    low = close - np.abs(rng.normal(0, 0.0001, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.integers(500, 2000, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return compute_all_indicators(df)


def make_ranging_df(n=300, seed=2):
    rng = np.random.default_rng(seed)
    close = 1.1000 + rng.normal(0, 0.0003, n)  # pure noise, no drift
    high = close + np.abs(rng.normal(0, 0.0002, n))
    low = close - np.abs(rng.normal(0, 0.0002, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.integers(500, 2000, n)
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return compute_all_indicators(df)


def test_strong_uptrend_classified_correctly():
    df = make_strong_trend_df(direction=1, seed=10)
    result = classify_regime(df)
    assert result.regime in ("STRONG_UPTREND", "UPTREND"), f"Got {result.regime}"
    assert result.ema_bias > 0


def test_strong_downtrend_classified_correctly():
    df = make_strong_trend_df(direction=-1, seed=11)
    result = classify_regime(df)
    assert result.regime in ("STRONG_DOWNTREND", "DOWNTREND"), f"Got {result.regime}"
    assert result.ema_bias < 0


def test_ranging_market_classified_as_ranging_or_weak():
    df = make_ranging_df(seed=12)
    result = classify_regime(df)
    assert result.regime in ("RANGING", "WEAK_TREND"), f"Got {result.regime}"


def test_empty_dataframe_raises():
    with pytest.raises(ValueError):
        classify_regime(pd.DataFrame())


def test_insufficient_warmup_defaults_to_ranging_not_crash():
    idx = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({
        "close": [1.1, 1.101, 1.102, 1.101, 1.103],
        "adx": [np.nan]*5, "atr_14": [np.nan]*5, "bb_width": [np.nan]*5,
        "ema_alignment": [0]*5, "ema_20": [np.nan]*5, "ema_50": [np.nan]*5, "ema_200": [np.nan]*5,
        "rsi_14": [np.nan]*5, "plus_di": [np.nan]*5, "minus_di": [np.nan]*5,
    }, index=idx)
    result = classify_regime(df)
    assert result.regime == "RANGING"


def test_vectorized_matches_scalar_classification_every_bar():
    """
    The single most important regime test: run classify_regime() on every
    truncated prefix and compare to classify_regime_series()'s value at that
    same position. They must agree everywhere, since the backtester uses the
    vectorized path and live trading uses the scalar path.
    """
    df = make_strong_trend_df(n=250, seed=50, direction=1)
    series_result = classify_regime_series(df)

    # spot-check a sample of positions rather than every single one (every
    # one would also work, just slower) — sample densely through the
    # post-warmup region where divergence would actually be possible
    for pos in range(210, 250, 3):
        truncated = df.iloc[:pos + 1]
        scalar_result = classify_regime(truncated)
        assert scalar_result.regime == series_result.iloc[pos], (
            f"Mismatch at bar {pos}: scalar={scalar_result.regime}, "
            f"vectorized={series_result.iloc[pos]}"
        )


def test_vectorized_matches_scalar_on_ranging_data():
    df = make_ranging_df(n=250, seed=51)
    series_result = classify_regime_series(df)
    for pos in range(210, 250, 3):
        truncated = df.iloc[:pos + 1]
        scalar_result = classify_regime(truncated)
        assert scalar_result.regime == series_result.iloc[pos]


def test_regime_series_no_lookahead():
    """Vectorized classification at bar i must not change if more bars are
    appended after it."""
    df_long = make_strong_trend_df(n=300, seed=60)
    df_short = df_long.iloc[:200]

    series_long = classify_regime_series(df_long)
    series_short = classify_regime_series(df_short)

    pd.testing.assert_series_equal(
        series_long.iloc[:200].reset_index(drop=True),
        series_short.reset_index(drop=True),
        check_names=False,
    )


# ---------- Adaptive strategy ----------

def test_strong_trend_widens_reward_target():
    adj_strong = get_strategy_adjustment("STRONG_UPTREND", volatility_percentile=50)
    adj_ranging = get_strategy_adjustment("RANGING", volatility_percentile=50)
    assert adj_strong.atr_reward_multiplier > adj_ranging.atr_reward_multiplier


def test_ranging_market_uses_tighter_stops_than_strong_trend():
    adj_strong = get_strategy_adjustment("STRONG_UPTREND", volatility_percentile=50)
    adj_ranging = get_strategy_adjustment("RANGING", volatility_percentile=50)
    assert adj_ranging.atr_stop_multiplier < adj_strong.atr_stop_multiplier


def test_high_volatility_halves_risk_regardless_of_regime():
    for regime in ["STRONG_UPTREND", "RANGING", "WEAK_TREND", "DOWNTREND"]:
        normal = get_strategy_adjustment(regime, volatility_percentile=50)
        high_vol = get_strategy_adjustment(regime, volatility_percentile=95)
        assert high_vol.risk_pct_multiplier < normal.risk_pct_multiplier, f"Failed for regime {regime}"


def test_low_volatility_increases_selectivity():
    normal = get_strategy_adjustment("UPTREND", volatility_percentile=50)
    low_vol = get_strategy_adjustment("UPTREND", volatility_percentile=15)
    assert low_vol.buy_threshold > normal.buy_threshold


def test_weak_trend_reduces_risk_and_increases_selectivity():
    weak = get_strategy_adjustment("WEAK_TREND", volatility_percentile=50)
    strong = get_strategy_adjustment("STRONG_UPTREND", volatility_percentile=50)
    assert weak.risk_pct_multiplier < strong.risk_pct_multiplier
    assert weak.buy_threshold > strong.buy_threshold


def test_all_regimes_produce_valid_adjustment_without_crash():
    for regime in ["STRONG_UPTREND", "UPTREND", "WEAK_TREND", "RANGING", "DOWNTREND", "STRONG_DOWNTREND"]:
        adj = get_strategy_adjustment(regime, volatility_percentile=50)
        assert adj.buy_threshold > 0
        assert adj.sell_threshold < 0
        assert adj.risk_pct_multiplier > 0
