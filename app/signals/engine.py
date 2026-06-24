"""
Signal generation engine: weighted scoring system over indicator conditions.

Design:
- Each condition is a small pure function: (indicator_row) -> Optional[float]
  returning a score contribution (positive = bullish, negative = bearish) or
  None if the condition doesn't apply / isn't confirmed (e.g. not enough data).
- The engine sums contributions per direction, normalizes to a 0-100
  confidence score, and only emits BUY/SELL once the score clears a threshold.
- Every contributing condition is recorded as a human-readable reason, so the
  EXPLAINABLE_AI requirement isn't bolted on afterward — it's a side effect of
  this scoring structure, not a separate "explain the decision" guess.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Literal
import pandas as pd

from app.fibonacci.engine import detect_active_swing, is_at_support, is_at_resistance
from app.core.json_safety import to_json_safe

SignalType = Literal["BUY", "SELL", "HOLD"]


@dataclass
class Reason:
    factor: str
    contribution: float  # signed score contribution
    detail: str


@dataclass
class Signal:
    instrument: str
    signal_type: SignalType
    confidence_score: float  # 0-100
    timestamp: pd.Timestamp
    reasons: list  # list[Reason]
    indicator_snapshot: dict
    timeframes_used: list
    mtf_agreement: bool


# --- Per-timeframe condition functions ---
# Each returns (score_contribution, Reason) or None.

def cond_rsi_oversold_overbought(row) -> Optional[tuple]:
    rsi = row.get("rsi_14")
    if pd.isna(rsi):
        return None
    if rsi < 30:
        return (15.0, Reason("RSI Oversold", 15.0, f"RSI {rsi:.1f} < 30"))
    if rsi > 70:
        return (-15.0, Reason("RSI Overbought", -15.0, f"RSI {rsi:.1f} > 70"))
    return None


def cond_macd_cross(row) -> Optional[tuple]:
    if row.get("macd_bullish_cross"):
        return (15.0, Reason("MACD Bullish Cross", 15.0, "MACD crossed above signal line"))
    if row.get("macd_bearish_cross"):
        return (-15.0, Reason("MACD Bearish Cross", -15.0, "MACD crossed below signal line"))
    return None


def cond_stochastic(row) -> Optional[tuple]:
    k = row.get("stoch_k")
    if pd.isna(k):
        return None
    if k < 20:
        return (8.0, Reason("Stochastic Oversold", 8.0, f"%K {k:.1f} < 20"))
    if k > 80:
        return (-8.0, Reason("Stochastic Overbought", -8.0, f"%K {k:.1f} > 80"))
    return None


def cond_adx_trend_strength(row) -> Optional[tuple]:
    """ADX alone is non-directional; it amplifies whatever directional bias
    already exists rather than voting on its own. Handled in the aggregator,
    not as an isolated condition, to avoid double-counting direction."""
    return None


def cond_ema_alignment(row) -> Optional[tuple]:
    align = row.get("ema_alignment")
    if align == 1:
        return (12.0, Reason("EMA Bullish Alignment", 12.0, "EMA20 > EMA50 > EMA200"))
    if align == -1:
        return (-12.0, Reason("EMA Bearish Alignment", -12.0, "EMA20 < EMA50 < EMA200"))
    return None


def cond_structure_break(row) -> Optional[tuple]:
    sb = row.get("structure_break")
    if sb == "BULLISH_BOS":
        return (10.0, Reason("Bullish Structure Break", 10.0, "Price closed above last swing high"))
    if sb == "BEARISH_BOS":
        return (-10.0, Reason("Bearish Structure Break", -10.0, "Price closed below last swing low"))
    return None


def cond_volume_confirmation(row) -> Optional[tuple]:
    """Volume spike doesn't have its own direction — it confirms/amplifies
    whatever else is happening on that bar. We surface it as a multiplier
    hint rather than a standalone vote; see apply_volume_amplifier below."""
    return None


PER_TIMEFRAME_CONDITIONS = [
    cond_rsi_oversold_overbought,
    cond_macd_cross,
    cond_stochastic,
    cond_ema_alignment,
    cond_structure_break,
]


def _score_single_timeframe(row, adx_threshold: float = 25.0) -> tuple:
    """Returns (raw_score, list[Reason]) for one timeframe's indicator row."""
    score = 0.0
    reasons = []

    for cond_fn in PER_TIMEFRAME_CONDITIONS:
        result = cond_fn(row)
        if result is not None:
            contribution, reason = result
            score += contribution
            reasons.append(reason)

    # ADX amplifies existing directional score rather than voting itself —
    # this avoids a flat/ranging market with high ADX-from-noise contributing
    # phantom direction.
    adx = row.get("adx")
    if not pd.isna(adx) and adx >= adx_threshold and score != 0:
        amplified = score * 1.25
        delta = amplified - score
        reasons.append(Reason("ADX Trend Confirmation", delta, f"ADX {adx:.1f} >= {adx_threshold}, amplifying existing bias"))
        score = amplified

    # Volume spike similarly amplifies rather than votes directionally
    if row.get("volume_spike") and score != 0:
        amplified = score * 1.10
        delta = amplified - score
        reasons.append(Reason("Volume Spike Confirmation", delta, "Relative volume >= 2x 20-bar average"))
        score = amplified

    return score, reasons


def _score_fibonacci(df_with_indicators: pd.DataFrame, current_price: float,
                      tolerance_pct: float = 0.15) -> Optional[tuple]:
    swing = detect_active_swing(df_with_indicators, lookback_confirmation=2)
    if swing is None:
        return None

    support_level = is_at_support(swing, current_price, tolerance_pct)
    if support_level is not None:
        return (10.0, Reason("Fib Support", 10.0, f"Price near {support_level.label} retracement (uptrend)"))

    resistance_level = is_at_resistance(swing, current_price, tolerance_pct)
    if resistance_level is not None:
        return (-10.0, Reason("Fib Resistance", -10.0, f"Price near {resistance_level.label} retracement (downtrend)"))

    return None


@dataclass
class TimeframeData:
    timeframe: str
    df_with_indicators: pd.DataFrame  # must already have indicators computed


def generate_signal(
    instrument: str,
    timeframe_data: list,  # list[TimeframeData], ordered e.g. [M15, M30, H1]
    buy_threshold: float = 60.0,
    sell_threshold: float = -60.0,
    require_mtf_agreement: bool = True,
    timeframe_weights: Optional[dict] = None,
) -> Signal:
    """
    Combines signals across multiple timeframes per the MULTI-TIMEFRAME
    requirement: a single timeframe's signal is never enough on its own.

    timeframe_weights: e.g. {"M15": 0.8, "M30": 1.0, "H1": 1.3} — higher
    timeframes get more say, since the spec requires the system to verify
    trend/momentum/ADX/EMA alignment ACROSS timeframes, not just average them
    blindly.
    """
    if not timeframe_data:
        raise ValueError("generate_signal requires at least one timeframe's data")

    weights = timeframe_weights or {tf.timeframe: 1.0 for tf in timeframe_data}

    per_tf_scores = {}
    per_tf_reasons = {}
    all_reasons = []
    weighted_total = 0.0
    total_weight = 0.0

    latest_row = None
    latest_close = None

    for tf in timeframe_data:
        df = tf.df_with_indicators
        if df.empty:
            continue
        row = df.iloc[-1]
        if tf.timeframe == timeframe_data[-1].timeframe:
            latest_row = row
            latest_close = float(row["close"])

        raw_score, reasons = _score_single_timeframe(row)
        weight = weights.get(tf.timeframe, 1.0)

        per_tf_scores[tf.timeframe] = raw_score
        per_tf_reasons[tf.timeframe] = reasons

        for r in reasons:
            all_reasons.append(Reason(f"[{tf.timeframe}] {r.factor}", r.contribution * weight, r.detail))

        weighted_total += raw_score * weight
        total_weight += weight

    # Fibonacci scored against the LAST (typically highest, most reliable) timeframe
    if latest_close is not None:
        last_tf_df = timeframe_data[-1].df_with_indicators
        fib_result = _score_fibonacci(last_tf_df, latest_close)
        if fib_result is not None:
            contribution, reason = fib_result
            fib_weight = weights.get(timeframe_data[-1].timeframe, 1.0)
            weighted_total += contribution * fib_weight
            all_reasons.append(Reason(reason.factor, contribution * fib_weight, reason.detail))

    # Normalize to a 0-100 confidence scale.
    # Max plausible weighted score is bounded (~5 conditions * ~15pts * 1.25 ADX * 1.10 vol * total_weight);
    # we clip rather than let outliers report >100% confidence.
    confidence_raw = abs(weighted_total)
    max_plausible = 70.0 * max(total_weight, 1.0)  # calibration constant, not a hard physical limit
    confidence_score = min(100.0, (confidence_raw / max_plausible) * 100.0) if max_plausible > 0 else 0.0

    # Multi-timeframe agreement: do all timeframes' raw (unweighted) scores
    # point the same direction as the combined score?
    combined_direction = 1 if weighted_total > 0 else (-1 if weighted_total < 0 else 0)
    agreements = []
    for tf_name, raw_score in per_tf_scores.items():
        tf_direction = 1 if raw_score > 0 else (-1 if raw_score < 0 else 0)
        agreements.append(tf_direction == combined_direction or tf_direction == 0)
    mtf_agreement = all(agreements) if agreements else False

    if require_mtf_agreement and not mtf_agreement:
        signal_type: SignalType = "HOLD"
        confidence_score = 0.0
        all_reasons.append(Reason("MTF Disagreement", 0.0,
                                   "Timeframes disagree on direction; no signal per multi-timeframe confirmation rule"))
    elif weighted_total >= buy_threshold:
        signal_type = "BUY"
    elif weighted_total <= sell_threshold:
        signal_type = "SELL"
    else:
        signal_type = "HOLD"
        confidence_score = 0.0

    indicator_snapshot = {}
    if latest_row is not None:
        for col in ["rsi_14", "macd", "macd_signal", "adx", "ema_alignment",
                    "stoch_k", "stoch_d", "atr_14", "bb_width", "structure_break"]:
            indicator_snapshot[col] = to_json_safe(latest_row.get(col))

    return Signal(
        instrument=instrument,
        signal_type=signal_type,
        confidence_score=round(confidence_score, 2),
        timestamp=pd.Timestamp.now("UTC"),
        reasons=all_reasons,
        indicator_snapshot=indicator_snapshot,
        timeframes_used=[tf.timeframe for tf in timeframe_data],
        mtf_agreement=mtf_agreement,
    )
