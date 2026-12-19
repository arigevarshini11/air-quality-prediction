from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


EXCLUDED_FEATURE_COLUMNS = {"City", "Date", "AQI_Bucket", "AQI"}


def prepare_temporal_data(
    frame: pd.DataFrame,
    target_column: str = "PM2.5",
    date_column: str = "Date",
    test_fraction: float = 0.2,
) -> dict[str, Any]:
    """Split chronologically and fit imputing/scaling statistics on train only."""
    if target_column not in frame.columns:
        raise ValueError(f"Required target column {target_column!r} is missing.")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    data = frame.copy()
    if date_column in data.columns:
        parsed_dates = pd.to_datetime(data[date_column], errors="coerce")
        if parsed_dates.notna().any():
            data = data.assign(_parsed_date=parsed_dates)
            data = data.sort_values("_parsed_date", kind="stable", na_position="last")
            data = data.drop(columns=["_parsed_date"])

    data[target_column] = pd.to_numeric(data[target_column], errors="coerce")
    data = data.dropna(subset=[target_column]).reset_index(drop=True)
    if len(data) < 3:
        raise ValueError("At least three rows with a valid target are required.")

    excluded = EXCLUDED_FEATURE_COLUMNS | {target_column}
    feature_columns = [
        column for column in data.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(data[column])
    ]
    if not feature_columns:
        raise ValueError("No numeric predictor columns were found.")

    features = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    feature_columns = [
        column for column in feature_columns
        if features[column].notna().any()
    ]
    features = features[feature_columns]
    if not feature_columns:
        raise ValueError("All candidate predictor columns are empty.")

    targets = data[target_column].to_numpy(dtype=float).reshape(-1, 1)
    split_index = int(len(data) * (1 - test_fraction))
    split_index = min(max(split_index, 1), len(data) - 1)

    x_train_raw = features.iloc[:split_index].copy()
    x_test_raw = features.iloc[split_index:].copy()
    y_train_raw = targets[:split_index]
    y_test_raw = targets[split_index:]

    # Medians are computed exclusively from the training partition.
    medians = x_train_raw.median(axis=0).fillna(0.0)
    x_train_imputed = x_train_raw.fillna(medians).fillna(0.0)
    x_test_imputed = x_test_raw.fillna(medians).fillna(0.0)

    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()

    x_train = feature_scaler.fit_transform(x_train_imputed)
    x_test = feature_scaler.transform(x_test_imputed)
    y_train = target_scaler.fit_transform(y_train_raw)
    y_test = target_scaler.transform(y_test_raw)

    return {
        "feature_columns": feature_columns,
        "data": data,
        "split_index": split_index,
        "x_train": np.asarray(x_train, dtype=np.float32),
        "x_test": np.asarray(x_test, dtype=np.float32),
        "y_train": np.asarray(y_train, dtype=np.float32),
        "y_test": np.asarray(y_test, dtype=np.float32),
        "y_train_raw": y_train_raw.reshape(-1),
        "y_test_raw": y_test_raw.reshape(-1),
        "x_all": np.asarray(np.vstack([x_train, x_test]), dtype=np.float32),
        "target_scaler": target_scaler,
        "feature_scaler": feature_scaler,
        "training_medians": medians,
    }


def build_lookback_sequences(
    features: np.ndarray,
    targets_scaled: np.ndarray,
    lookback: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build rolling feature windows; each window predicts the target at its end."""
    features = np.asarray(features, dtype=np.float32)
    targets = np.asarray(targets_scaled, dtype=np.float32).reshape(-1, 1)
    if lookback < 1:
        raise ValueError("lookback must be at least 1.")
    if len(features) != len(targets):
        raise ValueError("Feature and target row counts must match.")
    if len(features) <= lookback:
        raise ValueError("Not enough rows to create a lookback sequence.")

    sequences = []
    sequence_targets = []
    target_indices = []
    for target_index in range(lookback, len(features)):
        sequences.append(features[target_index - lookback:target_index])
        sequence_targets.append(targets[target_index])
        target_indices.append(target_index)

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(sequence_targets, dtype=np.float32),
        np.asarray(target_indices, dtype=np.int64),
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate standard MSE, RMSE, and MAE without arbitrary scaling."""
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if actual.size == 0 or actual.size != predicted.size:
        raise ValueError("Actual and predicted arrays must be non-empty and equal length.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    mse = float(mean_squared_error(actual, predicted))
    return {
        "MSE": mse,
        "RMSE": sqrt(mse),
        "MAE": float(mean_absolute_error(actual, predicted)),
    }
