"""GP maximum-likelihood baseline.

K = s2 * (k_theta(X, X) + lam I), lam frozen. Parameters phi = (log s2, log w_1..log w_p)
(p = 1 isotropic, d for ARD). Negative log marginal likelihood
  NLL = 0.5 y^T K^{-1} y + 0.5 log|K| + 0.5 N log(2 pi)
Gradient: dNLL/dphi_i = 0.5 tr(K^{-1} dK_i) - 0.5 alpha^T dK_i alpha, alpha = K^{-1} y, with
  dK/dlog s2 = K,  dK/dlog w_d = s2 * dTheta/dlog w_d.
Traces use tr(K^{-1} dK) = tr(Theta^{-1} dTheta) computed with Cholesky solves (no inverses).
Optimised with scipy L-BFGS-B from several random restarts; the best is kept.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .kernels import KernelSpec, lengthscale_to_w, median_heuristic_lengthscale, theta_matrix

LOG_BOUND = 20.0  # box bounds on every log-parameter for L-BFGS-B


def nll_and_grad(phi, X: np.ndarray, y: np.ndarray, spec: KernelSpec):
    """Negative log marginal likelihood and its gradient w.r.t. phi = (log s2, log w...)."""
    if spec.learn_lam:
        raise ValueError("MLE baseline uses a frozen lam")
    phi = np.asarray(phi, dtype=np.float64)
    log_s2, theta = phi[0], phi[1:]
    s2 = np.exp(log_s2)
    y = np.asarray(y, dtype=np.float64)
    N = y.size
    Theta, dTheta = theta_matrix(X, theta, spec, with_grad=True)
    cf = cho_factor(Theta, lower=True, check_finite=False)
    beta = cho_solve(cf, y, check_finite=False)  # Theta^{-1} y ; alpha = beta / s2
    quad = y @ beta  # y^T Theta^{-1} y
    logdet_theta = 2.0 * np.sum(np.log(np.diag(cf[0])))
    nll = 0.5 * quad / s2 + 0.5 * (N * log_s2 + logdet_theta) + 0.5 * N * np.log(2 * np.pi)

    grad = np.empty_like(phi)
    # d/dlog s2: 0.5 tr(I) - 0.5 alpha^T K alpha = 0.5 N - 0.5 quad / s2
    grad[0] = 0.5 * N - 0.5 * quad / s2
    for i in range(theta.size):
        tr = np.trace(cho_solve(cf, dTheta[i], check_finite=False))
        grad[1 + i] = 0.5 * tr - 0.5 * (beta @ dTheta[i] @ beta) / s2
    return float(nll), grad


def fit_mle(X: np.ndarray, y: np.ndarray, spec: KernelSpec, n_restarts: int = 5, seed: int = 0) -> dict:
    """Maximise the marginal likelihood from `n_restarts` random inits; keep the best.

    Inits: log s2 ~ U[log 0.1, log 10]; each lengthscale = m * exp(U[log 0.1, log 10]) where m is
    the median pairwise distance of X.
    Returns dict with theta (log w, KF-compatible), s2, nll, and per-restart results.
    """
    rng = np.random.default_rng(seed)
    m = median_heuristic_lengthscale(X)
    bounds = [(-LOG_BOUND, LOG_BOUND)] * (1 + spec.n_w)
    restarts = []
    for _ in range(n_restarts):
        log_s2 = rng.uniform(np.log(0.1), np.log(10.0))
        l = m * np.exp(rng.uniform(np.log(0.1), np.log(10.0), size=spec.n_w))
        phi0 = np.concatenate([[log_s2], np.log(lengthscale_to_w(l))])
        res = minimize(nll_and_grad, phi0, args=(X, y, spec), jac=True, method="L-BFGS-B", bounds=bounds)
        restarts.append({"phi0": phi0.tolist(), "phi": res.x.tolist(), "nll": float(res.fun),
                         "success": bool(res.success), "message": str(res.message), "nit": int(res.nit)})
    best = min(restarts, key=lambda r: r["nll"])
    phi = np.array(best["phi"])
    return {"theta": phi[1:], "s2": float(np.exp(phi[0])), "nll": best["nll"], "restarts": restarts}
