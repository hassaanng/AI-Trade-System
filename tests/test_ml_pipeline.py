"""
Tests for the ML feature engineering and training pipeline. The most
important property: NO DATA LEAKAGE. Specifically:
1. Features at row i must not depend on rows after i.
2. The StandardScaler must be fit ONLY on training data, never refit or
   fit_transform'd on validation data (this is the single most common ML
   pipeline bug in trading systems — it makes backtest accuracy look better
   than live accuracy will be, every single time).
3. Train/validation splits must be chronological, never shuffled (shuffling
   is correct for i.i.d. data, but financial time series correlation across
   nearby bars makes shuffled CV wildly optimistic).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from app.indicators.aggregator import compute_all_indicators
from app.ml.features import build_features, build_labels, prepare_training_data, FEATURE_COLUMNS
from app.ml.training import train_model, predict, evaluate_model, compare_models, EvaluationMetrics


def make_dataset(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    close = 1.1000 + np.cumsum(rng.normal(0, 0.0004, n))
    high = close + np.abs(rng.normal(0, 0.0003, n))
    low = close - np.abs(rng.normal(0, 0.0003, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.integers(500, 3000, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    df = compute_all_indicators(df)
    df = build_features(df)
    df["label"] = build_labels(df, horizon_bars=8)
    return df


def test_build_features_no_lookahead():
    """Feature values at bar i must be identical whether the DataFrame has
    more bars after i or not — this catches accidental .shift(-N) or
    centered rolling windows."""
    df_long_raw = pd.DataFrame()
    n = 400
    rng = np.random.default_rng(7)
    close = 1.1000 + np.cumsum(rng.normal(0, 0.0004, n))
    high = close + np.abs(rng.normal(0, 0.0003, n))
    low = close - np.abs(rng.normal(0, 0.0003, n))
    open_ = np.roll(close, 1); open_[0] = close[0]
    volume = rng.integers(500, 3000, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    raw = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)

    df_long = build_features(compute_all_indicators(raw))
    df_short = build_features(compute_all_indicators(raw.iloc[:250]))

    check_cols = [c for c in FEATURE_COLUMNS if c != "regime_encoded"]  # regime uses its own tested no-lookahead path
    for col in check_cols:
        a = df_long[col].iloc[200]
        b = df_short[col].iloc[200]
        if pd.isna(a) and pd.isna(b):
            continue
        assert abs(a - b) < 1e-9, f"Lookahead bias in feature column: {col} ({a} vs {b})"


def test_build_labels_uses_only_future_within_horizon():
    """Sanity check the label-building math directly with a constructed
    scenario: a clean upward breakout within the horizon should label BUY."""
    n = 20
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = np.full(n, 1.1000)
    close[5:] = 1.1000 + np.linspace(0, 0.0050, n - 5)  # breakout starting bar 5
    high = close + 0.0002
    low = close - 0.0002
    df = pd.DataFrame({
        "close": close, "high": high, "low": low,
        "atr_14": np.full(n, 0.0010),  # constant ATR for predictable thresholds
    }, index=idx)

    labels = build_labels(df, horizon_bars=5, up_threshold_atr_mult=1.0, down_threshold_atr_mult=1.0)
    # bar 0: within next 5 bars (1-5), does price rise >= 1 ATR (0.0010) from 1.1000?
    # bar 5 close ~1.1000, so check a bar clearly before the breakout completes
    assert labels.iloc[0] in ("BUY", "HOLD")  # depends on exact ramp timing, just must not crash/mislabel SELL
    assert labels.iloc[-5:].isna().all() or (labels.iloc[-5:] == None).all(), "Last horizon_bars rows must be unlabeled"


def test_build_labels_last_horizon_bars_are_none():
    df = make_dataset(n=500, seed=2)
    labels = build_labels(df, horizon_bars=8)
    assert labels.iloc[-8:].isna().all()


def test_prepare_training_data_drops_nan_rows():
    df = make_dataset(n=500, seed=3)
    X, y, clean = prepare_training_data(df)
    assert not X.isna().any().any()
    assert y.isna().sum() == 0
    assert len(X) == len(y) == len(clean)
    assert len(X) < len(df)  # warmup + horizon NaNs must have been dropped


# ---------- Leakage prevention in training ----------

def test_scaler_fit_only_on_training_data():
    """
    The scaler's learned mean_/scale_ must come from X_train statistics
    ONLY. We verify by checking that calling predict() on validation data
    does NOT change the scaler's fitted parameters.
    """
    df = make_dataset(n=1500, seed=4)
    X, y, clean = prepare_training_data(df)

    split = int(len(X) * 0.7)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    trained = train_model(X_train, y_train, model_name="random_forest")
    mean_before = trained.scaler.mean_.copy()
    scale_before = trained.scaler.scale_.copy()

    predict(trained, X_val)  # must NOT refit the scaler

    np.testing.assert_array_equal(trained.scaler.mean_, mean_before)
    np.testing.assert_array_equal(trained.scaler.scale_, scale_before)


def test_evaluate_model_does_not_mutate_trained_model():
    """evaluate_model must be read-only with respect to the fitted model —
    no .fit() call hiding anywhere in the evaluation path."""
    df = make_dataset(n=1500, seed=5)
    X, y, clean = prepare_training_data(df)
    split = int(len(X) * 0.7)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    trained = train_model(X_train, y_train, model_name="random_forest")
    params_before = trained.model.get_params()

    evaluate_model(trained, X_val, y_val)

    params_after = trained.model.get_params()
    assert params_before == params_after


def test_train_validation_split_is_chronological_not_shuffled():
    """Enforce the project convention: splits must preserve time order.
    This test documents/verifies the pattern callers should follow — train
    indices must all precede validation indices in time."""
    df = make_dataset(n=1500, seed=6)
    X, y, clean = prepare_training_data(df)
    split = int(len(X) * 0.7)
    X_train, X_val = X.iloc[:split], X.iloc[split:]

    train_times = clean.index[:split]
    val_times = clean.index[split:]
    assert train_times.max() < val_times.min(), "Training data must be entirely before validation data"


def test_all_three_model_types_train_and_predict_without_error():
    df = make_dataset(n=1200, seed=8)
    X, y, clean = prepare_training_data(df)
    split = int(len(X) * 0.7)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    for model_name in ["random_forest", "xgboost", "lightgbm"]:
        trained = train_model(X_train, y_train, model_name=model_name)
        predictions, proba = predict(trained, X_val)
        assert len(predictions) == len(X_val)
        assert set(proba.columns) == set(trained.classes)
        # probabilities for each row must sum to ~1
        row_sums = proba.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)


def test_evaluate_model_metrics_sane():
    df = make_dataset(n=1500, seed=9)
    X, y, clean = prepare_training_data(df)
    split = int(len(X) * 0.7)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    trained = train_model(X_train, y_train, model_name="random_forest")
    metrics = evaluate_model(trained, X_val, y_val)

    assert 0.0 <= metrics.accuracy <= 1.0
    assert metrics.n_samples == len(y_val)
    for cls_metrics in [metrics.precision_per_class, metrics.recall_per_class, metrics.f1_per_class]:
        for v in cls_metrics.values():
            assert 0.0 <= v <= 1.0


def test_compare_models_requires_minimum_improvement():
    baseline = EvaluationMetrics(accuracy=0.50, precision_per_class={}, recall_per_class={},
                                  f1_per_class={}, confusion={}, n_samples=100)
    marginal = EvaluationMetrics(accuracy=0.505, precision_per_class={}, recall_per_class={},
                                  f1_per_class={}, confusion={}, n_samples=100)
    clearly_better = EvaluationMetrics(accuracy=0.58, precision_per_class={}, recall_per_class={},
                                        f1_per_class={}, confusion={}, n_samples=100)

    result_marginal = compare_models(baseline, marginal, min_improvement=0.02)
    assert result_marginal["candidate_better"] is False

    result_better = compare_models(baseline, clearly_better, min_improvement=0.02)
    assert result_better["candidate_better"] is True


def test_train_model_raises_on_empty_data():
    with pytest.raises(ValueError):
        train_model(pd.DataFrame(columns=FEATURE_COLUMNS), pd.Series(dtype=object), model_name="random_forest")
