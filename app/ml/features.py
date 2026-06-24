"""
Feature engineering for the ML layer. Converts indicator-enriched OHLCV data
into a flat feature matrix + labels, ready for RF/XGBoost/LightGBM.

Critical anti-leakage rule: every feature at row i must be computable using
ONLY data available up to and including bar i. The label, by contrast, is
necessarily derived from FUTURE bars (did price go up or down over the next
N bars) — that's fine and expected for supervised learning, but it means the
label columns must be clearly separated and the walk-forward harness must
never let a model trained on rows whose labels peek past the validation
boundary leak into validation scoring. See app/ml/training.py for how the
split is enforced.
"""
import pandas as pd
import numpy as np

from app.regime.detector import classify_regime_series

FEATURE_COLUMNS = [
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "stoch_k", "stoch_d",
    "adx", "plus_di", "minus_di",
    "atr_14", "bb_width",
    "ema_alignment",
    "relative_volume",
    "rsi_distance_from_50",
    "price_vs_ema20_atr_normalized",
    "price_vs_ema50_atr_normalized",
    "macd_hist_slope",
    "momentum_5",
    "momentum_10",
    "returns_1",
    "returns_5",
    "fib_distance_normalized",
    "regime_encoded",
]

REGIME_ENCODING = {
    "STRONG_DOWNTREND": -2, "DOWNTREND": -1, "WEAK_TREND": 0,
    "RANGING": 0, "UPTREND": 1, "STRONG_UPTREND": 2,
}


def build_features(df_with_indicators: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the output of app.indicators.aggregator.compute_all_indicators and
    adds derived ML features. Returns a new DataFrame; does not mutate input.
    All operations here are rolling/shift-based — no centered windows, no
    using .shift(-N) anywhere, which would be the easiest way to accidentally
    leak the future into a feature.
    """
    out = df_with_indicators.copy()

    out["rsi_distance_from_50"] = out["rsi_14"] - 50.0

    atr_safe = out["atr_14"].replace(0, np.nan)
    out["price_vs_ema20_atr_normalized"] = (out["close"] - out["ema_20"]) / atr_safe
    out["price_vs_ema50_atr_normalized"] = (out["close"] - out["ema_50"]) / atr_safe

    out["macd_hist_slope"] = out["macd_hist"].diff()

    out["momentum_5"] = out["close"].pct_change(5)
    out["momentum_10"] = out["close"].pct_change(10)
    out["returns_1"] = out["close"].pct_change(1)
    out["returns_5"] = out["close"].pct_change(5)

    # distance to nearest Fibonacci retracement level as a fraction of ATR —
    # computed per-bar without using detect_active_swing's confirmation-lag
    # object machinery (too slow per-row); approximate using the rolling
    # swing high/low already computed, which carries the same no-lookahead
    # guarantee since swing flags themselves are already lag-confirmed.
    rolling_high = out["high"].rolling(50, min_periods=20).max()
    rolling_low = out["low"].rolling(50, min_periods=20).min()
    swing_range = (rolling_high - rolling_low).replace(0, np.nan)
    midpoint = (rolling_high + rolling_low) / 2
    out["fib_distance_normalized"] = (out["close"] - midpoint) / swing_range

    regime_series = classify_regime_series(out)
    out["regime_encoded"] = regime_series.map(REGIME_ENCODING).fillna(0).astype(int)

    return out


def build_labels(
    df_with_features: pd.DataFrame,
    horizon_bars: int = 8,
    up_threshold_atr_mult: float = 1.0,
    down_threshold_atr_mult: float = 1.0,
) -> pd.Series:
    """
    Label each bar i as BUY/SELL/HOLD based on what happens over the NEXT
    `horizon_bars` bars (this is intentional lookahead — labels for
    supervised learning necessarily come from the future; what matters is
    that FEATURES at row i never do, and that train/validation splits respect
    chronological order so a model never trains on a window whose horizon
    extends past the validation boundary it'll be scored on).

    BUY  if price rises by >= up_threshold_atr_mult * ATR within the horizon
    SELL if price falls by >= down_threshold_atr_mult * ATR within the horizon
    HOLD otherwise
    """
    n = len(df_with_features)
    close = df_with_features["close"].to_numpy()
    high = df_with_features["high"].to_numpy()
    low = df_with_features["low"].to_numpy()
    atr = df_with_features["atr_14"].to_numpy()

    labels = np.full(n, "HOLD", dtype=object)

    for i in range(n - horizon_bars):
        if np.isnan(atr[i]) or atr[i] <= 0:
            labels[i] = None
            continue
        entry = close[i]
        window_high = high[i + 1: i + 1 + horizon_bars].max()
        window_low = low[i + 1: i + 1 + horizon_bars].min()

        up_move = (window_high - entry) / atr[i]
        down_move = (entry - window_low) / atr[i]

        hit_up = up_move >= up_threshold_atr_mult
        hit_down = down_move >= down_threshold_atr_mult

        if hit_up and not hit_down:
            labels[i] = "BUY"
        elif hit_down and not hit_up:
            labels[i] = "SELL"
        elif hit_up and hit_down:
            # both thresholds crossed within the horizon — label by whichever
            # happened first, requires checking sequentially rather than just
            # the window max/min (which lose order information)
            labels[i] = _first_threshold_hit(
                close[i], high[i + 1: i + 1 + horizon_bars], low[i + 1: i + 1 + horizon_bars],
                atr[i], up_threshold_atr_mult, down_threshold_atr_mult,
            )
        else:
            labels[i] = "HOLD"

    # last horizon_bars rows have no valid forward window — label as None,
    # caller must drop these before training (can't evaluate what we can't see)
    labels[n - horizon_bars:] = None

    return pd.Series(labels, index=df_with_features.index, name="label")


def _first_threshold_hit(entry, highs, lows, atr, up_mult, down_mult):
    for h, l in zip(highs, lows):
        if (h - entry) / atr >= up_mult:
            return "BUY"
        if (entry - l) / atr >= down_mult:
            return "SELL"
    return "HOLD"  # shouldn't reach here given caller's hit_up/hit_down check, but safe fallback


def prepare_training_data(df_with_features_and_labels: pd.DataFrame) -> tuple:
    """
    Drops rows with any NaN feature or missing label, returns (X, y) ready
    for sklearn-style .fit(X, y). Returns the cleaned DataFrame too, so
    callers can trace back row -> timestamp for walk-forward bookkeeping.
    """
    cols = FEATURE_COLUMNS + ["label"]
    clean = df_with_features_and_labels[cols].dropna()
    X = clean[FEATURE_COLUMNS]
    y = clean["label"]
    return X, y, clean
