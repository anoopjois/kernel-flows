"""Synthetic data generators."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor

from .kernels import gaussian, lengthscale_to_w


def sample_gp_1d(rng: np.random.Generator, N: int, l_star: float, s2: float, noise_var: float):
    """x ~ U[0,1]^N, y ~ N(0, s2 * k_{l*}(x, x) + noise_var * I) (GP draw plus noise, sampled jointly).

    Sampled through the Cholesky factor of the noisy covariance; no jitter is added.
    Returns x with shape (N, 1) and y with shape (N,).
    """
    x = rng.uniform(size=(N, 1))
    C = s2 * gaussian(x, x, lengthscale_to_w(l_star)) + noise_var * np.eye(N)
    L = np.tril(cho_factor(C, lower=True)[0])
    return x, L @ rng.standard_normal(N)


def e2_function(X: np.ndarray) -> np.ndarray:
    """f(x) = sin(2 pi x1) + 2 (x2 - 0.5)^2; x3.. are irrelevant."""
    return np.sin(2 * np.pi * X[:, 0]) + 2 * (X[:, 1] - 0.5) ** 2


def sample_gp_1d_f_and_y(rng: np.random.Generator, N: int, l_star: float, s2: float, noise_var: float,
                         jitter: float = 1e-10):
    """x ~ U[0,1]^N, f ~ N(0, s2 * k_{l*}(x, x) + jitter * I), y = f + eps, eps ~ N(0, noise_var I).

    The jitter exists only so the Cholesky of the (numerically singular) noise-free covariance
    succeeds. Returns x (N, 1), f (N,), y (N,).
    """
    x = rng.uniform(size=(N, 1))
    C = s2 * gaussian(x, x, lengthscale_to_w(l_star)) + jitter * np.eye(N)
    L = np.tril(cho_factor(C, lower=True)[0])
    f = L @ rng.standard_normal(N)
    y = f + np.sqrt(noise_var) * rng.standard_normal(N)
    return x, f, y
