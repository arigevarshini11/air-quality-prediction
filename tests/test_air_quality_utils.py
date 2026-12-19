import numpy as np
import pandas as pd
import pytest

from air_quality_utils import (
    build_lookback_sequences,
    prepare_temporal_data,
    regression_metrics,
)


def test_preprocessing_uses_chronological_split_and_train_only_scaling():
    frame = pd.DataFrame({
        "Date": pd.date_range("2020-01-01", periods=5),
        "PM2.5": [10, 20, 30, 40, 50],
        "PM10": [1, 2, 3, 4, 1000],
        "AQI": [20, 30, 40, 50, 1000],
        "City": ["A"] * 5,
    })

    result = prepare_temporal_data(frame, test_fraction=0.2)

    assert result["split_index"] == 4
    assert result["feature_columns"] == ["PM10"]
    # The feature scaler's maximum must be from training rows (1..4), not test row 1000.
    assert result["feature_scaler"].data_max_[0] == 4
    assert result["x_test"][0, 0] > 1
    assert result["y_test"].shape == (1, 1)


def test_missing_values_are_imputed_from_training_median():
    frame = pd.DataFrame({
        "PM2.5": [1, 2, 3, 4, 5],
        "PM10": [1.0, np.nan, 3.0, 4.0, 999.0],
    })

    result = prepare_temporal_data(frame, date_column="", test_fraction=0.2)

    assert result["training_medians"]["PM10"] == 2.0
    assert np.isfinite(result["x_train"]).all()
    assert np.isfinite(result["x_test"]).all()


def test_build_lookback_sequences_tracks_target_indices():
    x = np.arange(20, dtype=np.float32).reshape(10, 2)
    y = np.arange(10, dtype=np.float32)

    sequences, targets, indices = build_lookback_sequences(x, y, lookback=3)

    assert sequences.shape == (7, 3, 2)
    assert targets.shape == (7, 1)
    assert indices.tolist() == [3, 4, 5, 6, 7, 8, 9]
    np.testing.assert_array_equal(sequences[0], x[:3])
    assert targets[0, 0] == 3


def test_regression_metrics_use_standard_unscaled_formula():
    metrics = regression_metrics(
        np.array([0.0, 2.0]),
        np.array([0.0, 4.0]),
    )

    assert metrics["MSE"] == 2.0
    assert metrics["RMSE"] == pytest.approx(np.sqrt(2.0))
    assert metrics["MAE"] == 1.0


def test_regression_metrics_reject_mismatched_arrays():
    with pytest.raises(ValueError):
        regression_metrics([1, 2], [1])
