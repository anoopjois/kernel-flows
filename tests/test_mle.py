"""Test 2 from CLAUDE.md (MLE NLL gradient) plus small checks on predict and the flow optimisers."""
import numpy as np
import pytest

from kf.flow import Adam, NormalisedSGD, kernel_flow
from kf.kernels import KernelSpec, gaussian, lengthscale_to_w
from kf.mle import nll_and_grad
from kf.predict import predict

H = 1e-6
GRAD_RTOL = 1e-5


def _data(rng, N, d):
    X = rng.uniform(size=(N, d))
    y = np.sin(2 * np.pi * X[:, 0]) + np.cos(3 * X @ np.linspace(1.0, 2.0, d))
    return X, y


CASES = [
    ("isotropic", KernelSpec(d=1, isotropic=True, lam=1e-3),
     [(0.5, lengthscale_to_w(0.1)), (2.0, lengthscale_to_w(0.3))]),
    ("ARD", KernelSpec(d=3, lam=1e-3),
     [(1.0, np.array([2.0, 5.0, 10.0])), (0.3, np.array([20.0, 1.0, 3.0]))]),
]


@pytest.mark.parametrize("label,spec,points", CASES, ids=[c[0] for c in CASES])
def test2_nll_gradient_finite_difference(label, spec, points):
    rng = np.random.default_rng(2)
    X, y = _data(rng, 60, spec.d)
    max_rel = 0.0
    for s2, w in points:
        phi = np.concatenate([[np.log(s2)], spec.pack(w)])
        _, g = nll_and_grad(phi, X, y, spec)
        g_fd = np.empty_like(phi)
        for i in range(phi.size):
            e = np.zeros_like(phi)
            e[i] = H
            g_fd[i] = (nll_and_grad(phi + e, X, y, spec)[0] - nll_and_grad(phi - e, X, y, spec)[0]) / (2 * H)
        max_rel = max(max_rel, (np.abs(g - g_fd) / np.abs(g)).max())
    print(f"\n[test 2] {label}: max relative NLL gradient error = {max_rel:.3e}")
    assert max_rel < GRAD_RTOL


def test_predict_interpolates_training_points():
    rng = np.random.default_rng(7)
    X, y = _data(rng, 30, 2)
    w = np.array([3.0, 3.0])
    lam = 1e-10
    f = predict(X, y, X, w, lam)
    np.testing.assert_allclose(f, y, atol=1e-5)
    # equals the explicit formula
    K = gaussian(X, X, w) + lam * np.eye(30)
    np.testing.assert_allclose(f, gaussian(X, X, w) @ np.linalg.solve(K, y), rtol=1e-6, atol=1e-8)


def test_optimisers_on_quadratic():
    for opt in (Adam(lr=1e-2), NormalisedSGD(lr=1e-2)):
        th = np.array([1.0, -2.0])
        for _ in range(3000):
            th = opt.step(th, 2 * th)
        assert np.linalg.norm(th) < 0.05


def test_kernel_flow_reproducible(tmp_path):
    rng = np.random.default_rng(8)
    X, y = _data(rng, 100, 1)
    spec = KernelSpec(d=1, isotropic=True, lam=1e-4)
    th0 = spec.pack(lengthscale_to_w(0.3))
    a = kernel_flow(X, y, spec, th0, N_f=20, n_steps=50, seed=3, run_dir=tmp_path / "a")
    b = kernel_flow(X, y, spec, th0, N_f=20, n_steps=50, seed=3)
    np.testing.assert_array_equal(a["theta_hist"], b["theta_hist"])
    np.testing.assert_allclose(a["theta_final"], a["theta_hist"][-10:].mean(axis=0))
    lines = (tmp_path / "a" / "metrics.csv").read_text().splitlines()
    assert lines[0] == "step,rho,theta_0" and len(lines) == 1 + 5
    assert (tmp_path / "a" / "config.json").exists()
