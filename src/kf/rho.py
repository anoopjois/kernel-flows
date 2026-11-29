"""The Kernel Flows loss rho and its analytic gradient (Owhadi & Yoo 2019, Cor. 4.1).

Batch convention: s_f are N_f global indices into the data; c are N_c *positions within the
batch* (so s_c = s_f[c]). Theta is the N_f x N_f matrix on the batch, Theta_c = Theta[c][:, c].

rho = 1 - (y_c^T Theta_c^{-1} y_c) / (y_f^T Theta^{-1} y_f)

All solves go through Cholesky factorisations; no explicit inverses.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .kernels import KernelSpec, theta_matrix


def sample_batch(rng: np.random.Generator, N: int, N_f: int, N_c: int | None = None):
    """Draw s_f (N_f of 0..N-1, no replacement) and c (N_c positions in the batch, no replacement).

    N_c defaults to round(N_f / 2). Returns (s_f, c) with s_c = s_f[c].
    """
    if N_c is None:
        N_c = int(round(N_f / 2))
    s_f = rng.choice(N, size=N_f, replace=False)
    c = rng.choice(N_f, size=N_c, replace=False)
    return s_f, c


def _solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cho_solve(cho_factor(A, lower=True, check_finite=False), b, check_finite=False)


def rho_from_theta(Theta: np.ndarray, y_f: np.ndarray, c: np.ndarray) -> float:
    """rho for a given batch matrix Theta, batch targets y_f and half-batch positions c."""
    y_f = np.asarray(y_f, dtype=np.float64)
    y_c = y_f[c]
    den = y_f @ _solve(Theta, y_f)
    num = y_c @ _solve(Theta[np.ix_(c, c)], y_c)
    return float(1.0 - num / den)


def rho_and_grad_from_theta(Theta: np.ndarray, dTheta: np.ndarray, y_f: np.ndarray, c: np.ndarray):
    """rho and d rho / d theta_i (Cor. 4.1), given dTheta of shape (p, N_f, N_f).

    yhat = Theta^{-1} y_f, zhat = Theta_c^{-1} y_c zero-padded to length N_f,
    d rho/d theta_i = -[(1 - rho) yhat^T dTheta_i yhat - zhat^T dTheta_i zhat] / (y_f^T yhat)
    """
    y_f = np.asarray(y_f, dtype=np.float64)
    yhat = _solve(Theta, y_f)
    zhat = np.zeros_like(y_f)
    zhat[c] = _solve(Theta[np.ix_(c, c)], y_f[c])
    den = y_f @ yhat
    num = y_f[c] @ zhat[c]
    rho = 1.0 - num / den
    q_y = np.einsum("i,pij,j->p", yhat, dTheta, yhat)
    q_z = np.einsum("i,pij,j->p", zhat, dTheta, zhat)
    grad = -((1.0 - rho) * q_y - q_z) / den
    return float(rho), grad


def rho(X: np.ndarray, y: np.ndarray, theta, spec: KernelSpec, s_f: np.ndarray, c: np.ndarray) -> float:
    """rho(theta) on the batch (s_f, c) of the data (X, y)."""
    Theta = theta_matrix(X[s_f], theta, spec, with_grad=False)
    return rho_from_theta(Theta, y[s_f], c)


def rho_and_grad(X: np.ndarray, y: np.ndarray, theta, spec: KernelSpec, s_f: np.ndarray, c: np.ndarray):
    """(rho, d rho / d theta) on the batch (s_f, c) of the data (X, y)."""
    Theta, dTheta = theta_matrix(X[s_f], theta, spec, with_grad=True)
    return rho_and_grad_from_theta(Theta, dTheta, y[s_f], c)
