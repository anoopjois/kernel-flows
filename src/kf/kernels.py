"""Gaussian ARD kernel with unit amplitude, and the parametrisation used by Kernel Flows.

k(x, x') = exp(-sum_d w_d (x_d - x'_d)^2)

Parameter vector theta = (log w_1 .. log w_d [, log lam]); in the isotropic case a single
shared log w. lam (the nugget) is either learned (last entry of theta) or frozen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sq_diffs(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """Per-coordinate squared differences, shape (d, n1, n2): D[d, i, j] = (X1[i,d] - X2[j,d])^2."""
    X1 = np.asarray(X1, dtype=np.float64)
    X2 = np.asarray(X2, dtype=np.float64)
    diff = X1.T[:, :, None] - X2.T[:, None, :]
    return diff * diff


def gaussian(X1: np.ndarray, X2: np.ndarray, w) -> np.ndarray:
    """Gaussian ARD kernel matrix k(X1, X2). w is a scalar (isotropic) or a length-d array."""
    D = sq_diffs(X1, X2)
    w = np.broadcast_to(np.asarray(w, dtype=np.float64), (D.shape[0],))
    return np.exp(-np.tensordot(w, D, axes=1))


def median_heuristic_lengthscale(X: np.ndarray) -> float:
    """Median Euclidean distance over all pairs i < j of the rows of X."""
    X = np.asarray(X, dtype=np.float64)
    d2 = sq_diffs(X, X).sum(axis=0)
    iu = np.triu_indices(X.shape[0], k=1)
    return float(np.median(np.sqrt(d2[iu])))


def lengthscale_to_w(l):
    """Isotropic lengthscale l -> weight w = 1 / (2 l^2)."""
    return 1.0 / (2.0 * np.asarray(l, dtype=np.float64) ** 2)


def w_to_lengthscale(w):
    """Weight w -> lengthscale l = 1 / sqrt(2 w)."""
    return 1.0 / np.sqrt(2.0 * np.asarray(w, dtype=np.float64))


@dataclass(frozen=True)
class KernelSpec:
    """How theta maps to (w, lam).

    d: input dimension.
    isotropic: one shared w if True, else one w per coordinate (ARD).
    learn_lam: if True, theta[-1] = log lam; otherwise lam is frozen at `lam`.
    lam: frozen nugget value (ignored when learn_lam is True).
    """

    d: int
    isotropic: bool = False
    learn_lam: bool = False
    lam: float = 1e-6

    @property
    def n_w(self) -> int:
        return 1 if self.isotropic else self.d

    @property
    def n_params(self) -> int:
        return self.n_w + (1 if self.learn_lam else 0)

    def unpack(self, theta) -> tuple[np.ndarray, float]:
        """theta -> (w as a length-d array, lam)."""
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (self.n_params,):
            raise ValueError(f"theta has shape {theta.shape}, expected ({self.n_params},)")
        w = np.exp(theta[: self.n_w])
        w = np.broadcast_to(w, (self.d,)).copy()
        lam = float(np.exp(theta[-1])) if self.learn_lam else float(self.lam)
        return w, lam

    def pack(self, w, lam: float | None = None) -> np.ndarray:
        """(w, lam) -> theta. For isotropic specs w must be a scalar."""
        logw = np.log(np.atleast_1d(np.asarray(w, dtype=np.float64)))
        if logw.shape != (self.n_w,):
            raise ValueError(f"w has shape {logw.shape}, expected ({self.n_w},)")
        if self.learn_lam:
            if lam is None:
                raise ValueError("lam is learned, so pack() needs a value for it")
            return np.concatenate([logw, [np.log(lam)]])
        return logw


def theta_matrix(X: np.ndarray, theta, spec: KernelSpec, with_grad: bool = True):
    """Theta = k_theta(X, X) + lam I and, optionally, dTheta/dtheta_i stacked as (p, N, N).

    dTheta/dlog w_d = -w_d * D_d * K   (isotropic: -w * (sum_d D_d) * K)
    dTheta/dlog lam = lam * I
    """
    w, lam = spec.unpack(theta)
    D = sq_diffs(X, X)
    K = np.exp(-np.tensordot(w, D, axes=1))
    N = K.shape[0]
    Theta = K + lam * np.eye(N)
    if not with_grad:
        return Theta
    dT = np.empty((spec.n_params, N, N))
    if spec.isotropic:
        dT[0] = -w[0] * D.sum(axis=0) * K
    else:
        dT[: spec.d] = -w[:, None, None] * D * K[None]
    if spec.learn_lam:
        dT[-1] = lam * np.eye(N)
    return Theta, dT
