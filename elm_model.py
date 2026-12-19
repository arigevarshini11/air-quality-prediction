"""A small Extreme Learning Machine-style regressor.

This implementation uses random hidden-layer weights and solves output weights
with regularised least squares. It does not perform a genetic algorithm search.
"""
from __future__ import annotations

import numpy as np


class RandomFeatureELMRegressor:
    def __init__(self, n_hidden: int = 100, alpha: float = 1e-3,
                 random_state: int | None = 42):
        if n_hidden < 1:
            raise ValueError("n_hidden must be at least 1.")
        if alpha < 0:
            raise ValueError("alpha must be non-negative.")
        self.n_hidden = n_hidden
        self.alpha = alpha
        self.random_state = random_state
        self.fitted_ = False

    def fit(self, X, y):
        features = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        if features.ndim != 2 or features.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if target.ndim == 2 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 1 or len(target) != len(features):
            raise ValueError("y must be a 1D array with one value per X row.")
        if not np.isfinite(features).all() or not np.isfinite(target).all():
            raise ValueError("Training data must contain only finite values.")

        rng = np.random.default_rng(self.random_state)
        self.input_weights_ = rng.normal(0.0, 1.0, (features.shape[1], self.n_hidden))
        self.biases_ = rng.normal(0.0, 1.0, self.n_hidden)
        hidden = np.tanh(features @ self.input_weights_ + self.biases_)
        gram = hidden.T @ hidden
        regularizer = self.alpha * np.eye(self.n_hidden)
        self.output_weights_ = np.linalg.solve(
            gram + regularizer, hidden.T @ target
        )
        self.n_features_in_ = features.shape[1]
        self.fitted_ = True
        return self

    def predict(self, X):
        if not self.fitted_:
            raise ValueError("The ELM regressor must be fitted before prediction.")
        features = np.asarray(X, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError("X must be 2D with the same feature count used in fit.")
        if not np.isfinite(features).all():
            raise ValueError("Prediction data must contain only finite values.")
        hidden = np.tanh(features @ self.input_weights_ + self.biases_)
        return hidden @ self.output_weights_
