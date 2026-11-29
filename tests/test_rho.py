"""Tests 1, 3, 4, 5, 6 from CLAUDE.md for kf.rho / kf.kernels."""
import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

from kf.kernels import KernelSpec, gaussian, lengthscale_to_w, theta_matrix
from kf.rho import rho, rho_and_grad, rho_from_theta, sample_batch

H = 1e-6
GRAD_RTOL = 1e-5


def _data(rng, N, d):
    X = rng.uniform(size=(N, d))
    # depends on every coordinate, so every ARD gradient component is non-negligible
    y = np.sin(2 * np.pi * X[:, 0]) + np.cos(3 * X @ np.linspace(1.0, 2.0, d))
    return X, y


def _fd_grad(X, y, theta, spec, s_f, c):
    g = np.empty_like(theta)
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = H
        g[i] = (rho(X, y, theta + e, spec, s_f, c) - rho(X, y, theta - e, spec, s_f, c)) / (2 * H)
    return g


# (label, spec, list of (w, lam) evaluation points)
GRAD_CASES = [
    ("isotropic", KernelSpec(d=1, isotropic=True, lam=1e-3),
     [(lengthscale_to_w(l), None) for l in (0.05, 0.1, 0.3)]),
    ("ARD", KernelSpec(d=3, isotropic=False, lam=1e-3),
     [(np.array([2.0, 5.0, 10.0]), None), (np.array([20.0, 1.0, 3.0]), None)]),
    ("ARD + lam learned", KernelSpec(d=3, isotropic=False, learn_lam=True),
     [(np.array([2.0, 5.0, 10.0]), 1e-2), (np.array([20.0, 1.0, 3.0]), 1e-3)]),
]


@pytest.mark.parametrize("label,spec,points", GRAD_CASES, ids=[c[0] for c in GRAD_CASES])
def test1_rho_gradient_finite_difference(label, spec, points):
    rng = np.random.default_rng(0)
    X, y = _data(rng, N=80, d=spec.d)
    max_rel = 0.0
    for w, lam in points:
        theta = spec.pack(w, lam)
        for _ in range(3):  # several batches per evaluation point
            s_f, c = sample_batch(rng, N=80, N_f=40)
            _, g = rho_and_grad(X, y, theta, spec, s_f, c)
            g_fd = _fd_grad(X, y, theta, spec, s_f, c)
            rel = np.abs(g - g_fd) / np.abs(g)
            max_rel = max(max_rel, rel.max())
    print(f"\n[test 1] {label}: max relative gradient error = {max_rel:.3e}")
    assert max_rel < GRAD_RTOL


def test_dtheta_matches_finite_difference():
    """Sanity check on the kernel derivative matrices themselves."""
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(15, 3))
    spec = KernelSpec(d=3, learn_lam=True)
    theta = spec.pack(np.array([2.0, 5.0, 0.5]), 1e-2)
    _, dT = theta_matrix(X, theta, spec)
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = H
        fd = (theta_matrix(X, theta + e, spec, False) - theta_matrix(X, theta - e, spec, False)) / (2 * H)
        np.testing.assert_allclose(dT[i], fd, rtol=1e-6, atol=1e-9)


def test3_rho_in_unit_interval():
    rng = np.random.default_rng(3)
    N, d = 200, 3
    X, y = _data(rng, N, d)
    spec = KernelSpec(d=d, learn_lam=True)
    vals = np.empty(1000)
    for k in range(1000):
        # lengthscales in [0.01, 1] per coordinate, lam in [1e-6, 1e-1]
        l = np.exp(rng.uniform(np.log(0.01), np.log(1.0), size=d))
        lam = np.exp(rng.uniform(np.log(1e-6), np.log(1e-1)))
        N_f = int(rng.integers(4, 101))
        s_f, c = sample_batch(rng, N, N_f)
        vals[k] = rho(X, y, spec.pack(lengthscale_to_w(l), lam), spec, s_f, c)
    print(f"\n[test 3] rho over 1000 draws: min = {vals.min():.3e}, max = {vals.max():.6f}")
    assert np.all(vals >= 0.0) and np.all(vals <= 1.0)


def test4_rho_two_ways():
    rng = np.random.default_rng(4)
    N, d = 150, 2
    X, y = _data(rng, N, d)
    spec = KernelSpec(d=d, lam=1e-3)
    max_diff = 0.0
    for _ in range(50):
        w = lengthscale_to_w(np.exp(rng.uniform(np.log(0.05), np.log(0.5), size=d)))
        s_f, c = sample_batch(rng, N, 60)
        Theta = gaussian(X[s_f], X[s_f], w) + spec.lam * np.eye(60)
        yf = y[s_f]
        a_f = cho_solve(cho_factor(Theta), yf)
        a_c = np.zeros(60)
        a_c[c] = cho_solve(cho_factor(Theta[np.ix_(c, c)]), yf[c])
        diff = a_f - a_c
        rho_rkhs = (diff @ Theta @ diff) / (a_f @ Theta @ a_f)
        rho_quot = rho(X, y, spec.pack(w), spec, s_f, c)
        max_diff = max(max_diff, abs(rho_rkhs - rho_quot))
    print(f"\n[test 4] max |rho_quotient - rho_rkhs| = {max_diff:.3e}")
    assert max_diff < 1e-10


@pytest.mark.parametrize("scale", [1e-3, 0.5, 7.0, 1e4])
def test5_rho_scale_invariant(scale):
    rng = np.random.default_rng(5)
    X, y = _data(rng, 100, 2)
    spec = KernelSpec(d=2, lam=1e-3)
    s_f, c = sample_batch(rng, 100, 50)
    Theta = theta_matrix(X[s_f], spec.pack(np.array([3.0, 8.0])), spec, with_grad=False)
    r1 = rho_from_theta(Theta, y[s_f], c)
    r2 = rho_from_theta(scale * Theta, y[s_f], c)
    assert abs(r1 - r2) < 1e-12


def test6_rho_zero_when_sc_equals_sf():
    rng = np.random.default_rng(6)
    X, y = _data(rng, 100, 2)
    spec = KernelSpec(d=2, lam=1e-3)
    s_f, _ = sample_batch(rng, 100, 50)
    c = rng.permutation(50)  # every position of the batch, in shuffled order
    r = rho(X, y, spec.pack(np.array([3.0, 8.0])), spec, s_f, c)
    assert abs(r) < 1e-12
