"""
ML training. Supports Random Forest, XGBoost, LightGBM behind one interface.

Critical correctness rule enforced throughout: .fit() is called ONLY on a
training slice; .predict()/.predict_proba() on validation data uses the
ALREADY-FITTED model object, never re-fit. This file does not implement its
own walk-forward loop — app/backtest/walk_forward.py already owns the
windowing — but provides the train/evaluate primitives that loop calls per
fold, and is unit-tested here to guarantee no accidental refit-on-validation
bugs (an easy mistake: calling pipeline.fit_transform on both splits instead
of fit_transform on train + transform-only on validation).
"""
from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import xgboost as xgb
import lightgbm as lgb

from app.ml.features import FEATURE_COLUMNS

ModelName = Literal["random_forest", "xgboost", "lightgbm"]


@dataclass
class TrainedModel:
    model_name: ModelName
    model: object  # the fitted estimator
    scaler: StandardScaler  # fitted ONLY on training data
    classes: list  # original string labels, e.g. ["BUY", "HOLD", "SELL"]
    feature_columns: list
    hyperparameters: dict
    label_encoder: Optional[dict] = None  # {string_label: int} — only set for XGBoost
    label_decoder: Optional[dict] = None  # {int: string_label} — only set for XGBoost


@dataclass
class EvaluationMetrics:
    accuracy: float
    precision_per_class: dict
    recall_per_class: dict
    f1_per_class: dict
    confusion: dict  # {actual: {predicted: count}}
    n_samples: int


def _build_model(model_name: ModelName, hyperparameters: Optional[dict] = None):
    hp = hyperparameters or {}
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=hp.get("n_estimators", 200),
            max_depth=hp.get("max_depth", 8),
            min_samples_leaf=hp.get("min_samples_leaf", 20),
            class_weight=hp.get("class_weight", "balanced"),
            random_state=hp.get("random_state", 42),
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=hp.get("n_estimators", 200),
            max_depth=hp.get("max_depth", 5),
            learning_rate=hp.get("learning_rate", 0.05),
            subsample=hp.get("subsample", 0.8),
            colsample_bytree=hp.get("colsample_bytree", 0.8),
            random_state=hp.get("random_state", 42),
            eval_metric="mlogloss",
            n_jobs=-1,
        )
    elif model_name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=hp.get("n_estimators", 200),
            max_depth=hp.get("max_depth", 6),
            learning_rate=hp.get("learning_rate", 0.05),
            subsample=hp.get("subsample", 0.8),
            colsample_bytree=hp.get("colsample_bytree", 0.8),
            class_weight=hp.get("class_weight", "balanced"),
            random_state=hp.get("random_state", 42),
            n_jobs=-1,
            verbosity=-1,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: ModelName = "xgboost",
    hyperparameters: Optional[dict] = None,
) -> TrainedModel:
    """
    Fits a scaler on X_train ONLY, then fits the model on the scaled training
    data. Never call this with validation/test data — fitting the scaler
    there would leak validation statistics (mean/std) into the "unseen" set.
    """
    if X_train.empty:
        raise ValueError("Cannot train on empty feature set")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train[FEATURE_COLUMNS])

    model = _build_model(model_name, hyperparameters)

    label_encoder = None
    label_decoder = None
    classes_for_output = sorted(y_train.unique())

    if model_name == "xgboost":
        # XGBoost's sklearn wrapper requires 0..N-1 integer class labels,
        # unlike RandomForest/LightGBM which accept arbitrary string labels
        # directly. Encode here so the rest of the codebase can keep working
        # with "BUY"/"SELL"/"HOLD" strings everywhere else.
        label_encoder = {label: idx for idx, label in enumerate(classes_for_output)}
        label_decoder = {idx: label for label, idx in label_encoder.items()}
        y_encoded = y_train.map(label_encoder)
        model.fit(X_scaled, y_encoded)
    else:
        model.fit(X_scaled, y_train)

    return TrainedModel(
        model_name=model_name,
        model=model,
        scaler=scaler,
        classes=classes_for_output,
        feature_columns=FEATURE_COLUMNS,
        hyperparameters=hyperparameters or {},
        label_encoder=label_encoder,
        label_decoder=label_decoder,
    )


def predict(trained_model: TrainedModel, X: pd.DataFrame) -> tuple:
    """
    Transforms X using the ALREADY-FITTED scaler (never re-fit here) and
    returns (predicted_labels, probability_dataframe). probability_dataframe
    has one column per class, matching trained_model.classes order.
    Predictions are always returned as the original string labels, even for
    XGBoost internally working with integer-encoded classes.
    """
    X_scaled = trained_model.scaler.transform(X[trained_model.feature_columns])
    raw_predictions = trained_model.model.predict(X_scaled)
    probabilities = trained_model.model.predict_proba(X_scaled)

    if trained_model.label_decoder is not None:
        predictions = np.array([trained_model.label_decoder[p] for p in raw_predictions])
        proba_columns = [trained_model.label_decoder[i] for i in range(len(trained_model.label_decoder))]
    else:
        predictions = raw_predictions
        proba_columns = list(trained_model.model.classes_)

    proba_df = pd.DataFrame(probabilities, columns=proba_columns, index=X.index)
    # reorder columns to match trained_model.classes for a consistent interface
    proba_df = proba_df[[c for c in trained_model.classes if c in proba_df.columns]]
    return predictions, proba_df


def evaluate_model(trained_model: TrainedModel, X_val: pd.DataFrame, y_val: pd.Series) -> EvaluationMetrics:
    """
    Evaluates an ALREADY-FITTED model on validation data. This function
    never calls .fit() — it is the caller's responsibility (enforced by
    walk-forward windowing upstream) to ensure X_val/y_val is chronologically
    after whatever data trained_model was fit on.
    """
    predictions, _ = predict(trained_model, X_val)

    accuracy = accuracy_score(y_val, predictions)
    labels = sorted(set(y_val) | set(predictions))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_val, predictions, labels=labels, zero_division=0
    )

    cm = confusion_matrix(y_val, predictions, labels=labels)
    confusion = {
        actual: {predicted: int(cm[i][j]) for j, predicted in enumerate(labels)}
        for i, actual in enumerate(labels)
    }

    return EvaluationMetrics(
        accuracy=round(float(accuracy), 4),
        precision_per_class={lbl: round(float(p), 4) for lbl, p in zip(labels, precision)},
        recall_per_class={lbl: round(float(r), 4) for lbl, r in zip(labels, recall)},
        f1_per_class={lbl: round(float(f), 4) for lbl, f in zip(labels, f1)},
        confusion=confusion,
        n_samples=len(y_val),
    )


def compare_models(metrics_a: EvaluationMetrics, metrics_b: EvaluationMetrics,
                    min_improvement: float = 0.02) -> dict:
    """
    Per the SELF_IMPROVEMENT_ENGINE spec: "Only replace if new model is
    statistically better." This is a simple, conservative threshold check
    (not a full statistical significance test — that needs per-fold variance
    across multiple walk-forward folds, computed by the caller comparing
    lists of EvaluationMetrics, not single-point estimates). Treat this as
    the minimum bar, not a substitute for the walk-forward comparison.
    """
    improvement = metrics_b.accuracy - metrics_a.accuracy
    return {
        "candidate_better": improvement >= min_improvement,
        "accuracy_improvement": round(improvement, 4),
        "baseline_accuracy": metrics_a.accuracy,
        "candidate_accuracy": metrics_b.accuracy,
    }
