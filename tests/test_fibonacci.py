"""
Tests for the Fibonacci engine. Levels are checked against hand-computed
values, not just "does it run" — a flipped sign here silently turns every
"support" zone into a "resistance" zone and vice versa.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import pytest

from app.fibonacci.engine import (
    detect_active_swing, nearest_level, is_at_support, is_at_resistance,
    price_near_level, _build_levels
)
from app.indicators.trend import swing_highs_lows


def test_build_levels_upswing_hand_computed():
    """
    Upswing from 1.1000 (low) to 1.1100 (high). diff = 0.0100.
    Retracement is measured DOWN from the high:
      0%   -> 1.1100
      23.6%-> 1.1100 - 0.0100*0.236 = 1.10764
      50%  -> 1.1100 - 0.0050      = 1.1050
      61.8%-> 1.1100 - 0.00618     = 1.10382
      100% -> 1.1000
    """
    levels = _build_levels(swing_high=1.1100, swing_low=1.1000, direction="UP")
    by_label = {l.label: l.price for l in levels if l.kind == "retracement"}

    assert by_label["0.0%"] == pytest.approx(1.1100, abs=1e-6)
    assert by_label["23.6%"] == pytest.approx(1.10764, abs=1e-6)
    assert by_label["50.0%"] == pytest.approx(1.1050, abs=1e-6)
    assert by_label["61.8%"] == pytest.approx(1.10382, abs=1e-6)
    assert by_label["100.0%"] == pytest.approx(1.1000, abs=1e-6)


def test_build_levels_downswing_hand_computed():
    """
    Downswing: high came first at 1.1100, then low at 1.1000. diff = 0.0100.
    Retracement is measured UP from the low:
      0%   -> 1.1000
      50%  -> 1.1050
      100% -> 1.1100
    """
    levels = _build_levels(swing_high=1.1100, swing_low=1.1000, direction="DOWN")
    by_label = {l.label: l.price for l in levels if l.kind == "retracement"}

    assert by_label["0.0%"] == pytest.approx(1.1000, abs=1e-6)
    assert by_label["50.0%"] == pytest.approx(1.1050, abs=1e-6)
    assert by_label["100.0%"] == pytest.approx(1.1100, abs=1e-6)


def test_extension_levels_upswing():
    """Extensions on an upswing project BELOW the low (continuation if it reverses)."""
    levels = _build_levels(swing_high=1.1100, swing_low=1.1000, direction="UP")
    ext = {l.label: l.price for l in levels if l.kind == "extension"}
    assert ext["127.2%"] < 1.1000
    assert ext["161.8%"] < ext["127.2%"]


def make_swing_df():
    """
    Construct a clear W-ish shape with one prominent swing HIGH followed by
    one prominent swing LOW, each with enough flanking bars to confirm under
    lookback=2. This gives detect_active_swing both points it needs.

    Shape: rises to a peak (index 2), falls to a trough (index 7), rises again.
    """
    highs = [1.1010, 1.1030, 1.1060, 1.1040, 1.1020, 1.1000, 1.0980, 1.0960, 1.0980, 1.1000, 1.1020]
    lows = [1.1000, 1.1020, 1.1050, 1.1030, 1.1010, 1.0990, 1.0970, 1.0950, 1.0970, 1.0990, 1.1010]
    closes = [(h + l) / 2 for h, l in zip(highs, lows)]
    idx = pd.date_range("2026-01-01", periods=len(highs), freq="h", tz="UTC")
    df = pd.DataFrame({"high": highs, "low": lows, "close": closes}, index=idx)
    swing_df = swing_highs_lows(df["high"], df["low"], lookback=2)
    df["is_swing_high"] = swing_df["is_swing_high"]
    df["is_swing_low"] = swing_df["is_swing_low"]
    return df


def test_detect_active_swing_finds_v_shape_low():
    df = make_swing_df()
    swing = detect_active_swing(df, lookback_confirmation=2)
    assert swing is not None
    # the swing low should be at index 7 (1.0950), the trough of the W-shape
    assert swing.swing_low_price == pytest.approx(1.0950, abs=1e-6)
    # the swing high (index 2, 1.1060) came before the low -> direction DOWN
    assert swing.swing_high_price == pytest.approx(1.1060, abs=1e-6)
    assert swing.direction == "DOWN"


def test_detect_active_swing_returns_none_with_insufficient_data():
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({
        "high": [1.10, 1.11, 1.105], "low": [1.09, 1.10, 1.095],
        "is_swing_high": [False, False, False], "is_swing_low": [False, False, False],
    }, index=idx)
    assert detect_active_swing(df) is None


def test_nearest_level_picks_closest():
    levels = _build_levels(1.1100, 1.1000, "UP")
    from app.fibonacci.engine import FibSwing
    swing = FibSwing(1.1100, pd.Timestamp.now(), 1.1000, pd.Timestamp.now(), "UP", levels)
    nearest = nearest_level(swing, current_price=1.1051, kind="retracement")
    assert nearest.label == "50.0%"


def test_is_at_support_only_fires_on_upswing():
    levels_up = _build_levels(1.1100, 1.1000, "UP")
    from app.fibonacci.engine import FibSwing
    swing_up = FibSwing(1.1100, pd.Timestamp.now(), 1.1000, pd.Timestamp.now(), "UP", levels_up)

    # price sitting right at the 61.8% retracement (1.10382) should register as support
    result = is_at_support(swing_up, current_price=1.10382, tolerance_pct=0.05)
    assert result is not None
    assert result.label == "61.8%"

    # same swing object but DOWN direction should never report support
    swing_down = FibSwing(1.1100, pd.Timestamp.now(), 1.1000, pd.Timestamp.now(), "DOWN", levels_up)
    assert is_at_support(swing_down, current_price=1.10382, tolerance_pct=0.05) is None


def test_price_near_level_tolerance():
    from app.fibonacci.engine import FibLevel
    level = FibLevel(ratio=0.5, price=1.1050, label="50.0%", kind="retracement")
    assert price_near_level(1.1051, level, tolerance_pct=0.05) is True   # ~0.009% away
    assert price_near_level(1.1200, level, tolerance_pct=0.05) is False  # far away


def test_no_lookahead_active_swing_stable():
    """The detected active swing at a cutoff point must not change if more
    bars are appended after it — same principle as the indicator tests."""
    df = make_swing_df()
    extra_highs = [1.1070, 1.1080, 1.1090]
    extra_lows = [1.1060, 1.1070, 1.1080]
    idx_extra = pd.date_range(df.index[-1] + pd.Timedelta(hours=1), periods=3, freq="h", tz="UTC")
    df_extra = pd.DataFrame({"high": extra_highs, "low": extra_lows,
                             "close": [(h+l)/2 for h, l in zip(extra_highs, extra_lows)]}, index=idx_extra)
    df_long = pd.concat([df[["high", "low", "close"]], df_extra])
    swing_df_long = swing_highs_lows(df_long["high"], df_long["low"], lookback=2)
    df_long["is_swing_high"] = swing_df_long["is_swing_high"]
    df_long["is_swing_low"] = swing_df_long["is_swing_low"]

    swing_short = detect_active_swing(df, lookback_confirmation=2)
    # truncate df_long back to the same point in time as df for a fair comparison
    swing_long_truncated = detect_active_swing(df_long.loc[:df.index[-1]], lookback_confirmation=2)

    assert swing_short.swing_low_price == swing_long_truncated.swing_low_price
    assert swing_short.swing_high_price == swing_long_truncated.swing_high_price
