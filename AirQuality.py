"""Chronological PM2.5 regression comparison using common lookback windows.

Run from the repository root after placing Dataset/Dataset.csv in place.
All compared models receive the same historical feature windows and predict
the target at the end of each window. The final chronological holdout is not
used for training or validation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVR

from air_quality_utils import (
    build_lookback_sequences,
    prepare_temporal_data,
    regression_metrics,
)
from elm_model import RandomFeatureELMRegressor


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset" / "Dataset.csv"
OUTPUT_DIR = ROOT / "outputs"


def train_bilstm(x_train_seq, y_train_seq, x_test_seq, epochs=100):
    """Train a BiLSTM on training-period windows and predict holdout windows."""
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Input, LSTM
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for the BiLSTM comparison. "
            "Install the dependencies from requirements.txt."
        ) from exc

    tf.keras.utils.set_random_seed(42)
    lookback, n_features = x_train_seq.shape[1], x_train_seq.shape[2]
    if len(x_train_seq) < 5 or len(x_test_seq) == 0:
        raise ValueError(
            "Not enough rows for the selected lookback and chronological split."
        )

    model = Sequential([
        Input(shape=(lookback, n_features)),
        Bidirectional(LSTM(32)),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    model.fit(
        x_train_seq,
        y_train_seq,
        validation_split=0.2,
        shuffle=False,
        epochs=epochs,
        batch_size=16,
        callbacks=[early_stopping],
        verbose=1,
    )
    return model.predict(x_test_seq, verbose=0).reshape(-1), model


def main():
    parser = argparse.ArgumentParser(description="Compare PM2.5 regression models.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--skip-bilstm", action="store_true",
                        help="Run SVR and ELM only; does not require TensorFlow.")
    parser.add_argument("--lookback", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.dataset}. Obtain the original dataset, "
            "check its licence, and place it at Dataset/Dataset.csv."
        )

    frame = pd.read_csv(args.dataset)
    prepared = prepare_temporal_data(frame, target_column="PM2.5")
    y_all = np.vstack([prepared["y_train"], prepared["y_test"]])
    x_seq, y_seq, target_indices = build_lookback_sequences(
        prepared["x_all"], y_all, lookback=args.lookback
    )
    train_mask = target_indices < prepared["split_index"]
    test_mask = target_indices >= prepared["split_index"]
    x_train_seq, y_train_seq = x_seq[train_mask], y_seq[train_mask]
    x_test_seq, y_test_seq = x_seq[test_mask], y_seq[test_mask]
    test_indices = target_indices[test_mask]

    if len(x_train_seq) < 5 or len(x_test_seq) == 0:
        raise ValueError(
            "Not enough rows for this lookback. Reduce --lookback or use a larger dataset."
        )

    # Flatten exactly the same historical window for the two non-sequence baselines.
    x_train_flat = x_train_seq.reshape(len(x_train_seq), -1)
    x_test_flat = x_test_seq.reshape(len(x_test_seq), -1)
    y_train = y_train_seq.reshape(-1)

    print(f"Rows after target cleaning: {len(prepared['data'])}")
    print(f"Predictors: {prepared['feature_columns']}")
    print(f"Lookback: {args.lookback} prior observations")
    print(f"Training windows: {len(x_train_seq)} | Holdout windows: {len(x_test_seq)}")
    print("All models use the same historical feature windows.")
    print("Imputation and scalers were fitted on training rows only.")

    predictions_scaled = {}

    svr = SVR()
    svr.fit(x_train_flat, y_train)
    predictions_scaled["SVR"] = svr.predict(x_test_flat)

    elm = RandomFeatureELMRegressor(n_hidden=100, alpha=1e-3, random_state=42)
    elm.fit(x_train_flat, y_train)
    predictions_scaled["ELM (random hidden layer)"] = elm.predict(x_test_flat)

    if not args.skip_bilstm:
        bilstm_scaled, model = train_bilstm(
            x_train_seq, y_train_seq, x_test_seq, epochs=args.epochs
        )
        predictions_scaled["BiLSTM"] = bilstm_scaled
        OUTPUT_DIR.mkdir(exist_ok=True)
        model.save(OUTPUT_DIR / "pm25_bilstm.keras")

    target_scaler = prepared["target_scaler"]
    y_test_original = target_scaler.inverse_transform(
        y_test_seq.reshape(-1, 1)
    ).reshape(-1)
    results = []
    prediction_frame = pd.DataFrame({
        "row_index": test_indices,
        "actual_PM2.5": y_test_original,
    })

    if "Date" in prepared["data"].columns:
        prediction_frame.insert(
            1, "Date",
            prepared["data"].iloc[test_indices]["Date"].astype(str).to_numpy()
        )

    for name, prediction in predictions_scaled.items():
        prediction_original = target_scaler.inverse_transform(
            np.asarray(prediction).reshape(-1, 1)
        ).reshape(-1)
        metrics = regression_metrics(y_test_original, prediction_original)
        results.append({"Model": name, **metrics})
        prediction_frame[f"predicted_{name}"] = prediction_original

    OUTPUT_DIR.mkdir(exist_ok=True)
    metrics_frame = pd.DataFrame(results)
    metrics_frame.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    prediction_frame.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

    print("\nChronological holdout metrics (original PM2.5 units):")
    print(metrics_frame.to_string(index=False))

    if "BiLSTM" in predictions_scaled:
        plt.figure(figsize=(11, 5))
        plt.plot(y_test_original, label="Measured PM2.5")
        plt.plot(prediction_frame["predicted_BiLSTM"], label="Predicted PM2.5")
        plt.title("BiLSTM PM2.5 estimation on chronological holdout")
        plt.xlabel("Holdout observation")
        plt.ylabel("PM2.5")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "bilstm_holdout_comparison.png", dpi=150)
        plt.close()

    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
