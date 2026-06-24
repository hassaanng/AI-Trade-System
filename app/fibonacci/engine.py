"""
Fibonacci engine: detects the active swing (most recent confirmed swing high
and swing low) and computes retracement + extension levels from it.

Key design decision: levels are computed from the LAST CONFIRMED swing pair,
using the swing detection from app/indicators/trend.py (which already
guarantees no lookahead bias). "Confirmed" means the swing's confirmation
lookback window has fully passed — we never draw a Fib level off a swing
the market hasn't actually finished revealing yet.
"""
from dataclasses import dataclass, field
from typing import Optional, Literal
import pandas as pd

RETRACEMENT_RATIOS = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
EXTENSION_RATIOS = [1.272, 1.618, 2.618]


@dataclass
class FibLevel:
    ratio: float
    price: float
    label: str  # "23.6%", "61.8%", etc.
    kind: Literal["retracement", "extension"]


@dataclass
class FibSwing:
    swing_high_price: float
    swing_high_time: pd.Timestamp
    swing_low_price: float
    swing_low_time: pd.Timestamp
    direction: Literal["UP", "DOWN"]  # UP = low came first (measuring an upswing), DOWN = high came first
    levels: list = field(default_factory=list)


def _build_levels(swing_high: float, swing_low: float, direction: str) -> list:
    levels = []
    diff = swing_high - swing_low

    for ratio in RETRACEMENT_RATIOS:
        if direction == "UP":
            # retracement measured DOWN from the high
            price = swing_high - diff * ratio
        else:
            # retracement measured UP from the low
            price = swing_low + diff * ratio
        levels.append(FibLevel(ratio=ratio, price=round(price, 6),
                                label=f"{ratio*100:.1f}%", kind="retracement"))

    for ratio in EXTENSION_RATIOS:
        if direction == "UP":
            price = swing_high - diff * ratio  # extension below the low, continuation target if reversing
        else:
            price = swing_low + diff * ratio
        levels.append(FibLevel(ratio=ratio, price=round(price, 6),
                                label=f"{ratio*100:.1f}%", kind="extension"))

    return levels


def detect_active_swing(df_with_swings: pd.DataFrame, lookback_confirmation: int = 2) -> Optional[FibSwing]:
    """
    df_with_swings must have columns: high, low, close, is_swing_high, is_swing_low
    (from app.indicators.trend.swing_highs_lows), indexed by timestamp.

    Finds the most recent CONFIRMED swing high and swing low and builds the
    Fibonacci levels between them. "Confirmed" = there are at least
    `lookback_confirmation` bars after the swing bar (matching the confirmation
    lag swing_highs_lows already uses internally).

    Returns None if there isn't yet a confirmed swing high AND swing low pair.
    """
    n = len(df_with_swings)
    if n < lookback_confirmation + 1:
        return None

    # only consider swings confirmed at least `lookback_confirmation` bars ago
    confirmable = df_with_swings.iloc[: n - lookback_confirmation]

    swing_highs = confirmable[confirmable["is_swing_high"]]
    swing_lows = confirmable[confirmable["is_swing_low"]]

    if swing_highs.empty or swing_lows.empty:
        return None

    last_high_time = swing_highs.index[-1]
    last_low_time = swing_lows.index[-1]

    swing_high_price = float(swing_highs["high"].iloc[-1])
    swing_low_price = float(swing_lows["low"].iloc[-1])

    direction: Literal["UP", "DOWN"] = "UP" if last_low_time < last_high_time else "DOWN"

    levels = _build_levels(swing_high_price, swing_low_price, direction)

    return FibSwing(
        swing_high_price=swing_high_price,
        swing_high_time=last_high_time,
        swing_low_price=swing_low_price,
        swing_low_time=last_low_time,
        direction=direction,
        levels=levels,
    )


def nearest_level(fib_swing: FibSwing, current_price: float, kind: Optional[str] = None) -> Optional[FibLevel]:
    """Find the Fib level closest to current price, optionally filtered to
    'retracement' or 'extension'."""
    candidates = fib_swing.levels if kind is None else [l for l in fib_swing.levels if l.kind == kind]
    if not candidates:
        return None
    return min(candidates, key=lambda l: abs(l.price - current_price))


def price_near_level(current_price: float, level: FibLevel, tolerance_pct: float = 0.1) -> bool:
    """True if current_price is within tolerance_pct% of the given level's price."""
    if level.price == 0:
        return False
    return abs(current_price - level.price) / abs(level.price) * 100 <= tolerance_pct


def is_at_support(fib_swing: FibSwing, current_price: float, tolerance_pct: float = 0.1) -> Optional[FibLevel]:
    """
    Returns the retracement level acting as support if price is currently near
    one, in the context of an upswing (price pulling back into a Fib zone
    during an uptrend = potential long entry zone). None otherwise.
    """
    if fib_swing.direction != "UP":
        return None
    for level in fib_swing.levels:
        if level.kind == "retracement" and price_near_level(current_price, level, tolerance_pct):
            return level
    return None


def is_at_resistance(fib_swing: FibSwing, current_price: float, tolerance_pct: float = 0.1) -> Optional[FibLevel]:
    """Mirror of is_at_support for downswings (potential short entry zone)."""
    if fib_swing.direction != "DOWN":
        return None
    for level in fib_swing.levels:
        if level.kind == "retracement" and price_near_level(current_price, level, tolerance_pct):
            return level
    return None
