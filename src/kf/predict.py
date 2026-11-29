"""Kernel interpolation / GP mean prediction used by every method.

f_hat(x*) = k(x*, X) (k(X, X) + lam I)^{-1} y, on all training points.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .kernels import gaussian


def predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, w, lam: float) -> np.ndarray:
    K = gaussian(X_train, X_train, w) + lam * np.eye(X_train.shape[0])
    coef = cho_solve(cho_factor(K, lower=True, check_finite=False), np.asarray(y_train, dtype=np.float64),
                     check_finite=False)
    return gaussian(X_test, X_train, w) @ coef


def relative_rmse(f_pred: np.ndarray, f_true: np.ndarray) -> float:
    """RMSE / std(f_true)."""
    f_pred = np.asarray(f_pred, dtype=np.float64)
    f_true = np.asarray(f_true, dtype=np.float64)
    return float(np.sqrt(np.mean((f_pred - f_true) ** 2)) / np.std(f_true))
