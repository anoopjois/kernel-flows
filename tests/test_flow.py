"""Checks on the variance-reduced / scheduled options of kernel_flow."""
import numpy as np

from kf.flow import Adam, kernel_flow
from kf.kernels import KernelSpec
from kf.rho import rho_and_grad, sample_batch


def _setup():
    rng = np.random.default_rng(11)
    X = rng.uniform(size=(120, 3))
    y = np.sin(2 * np.pi * X[:, 0]) + X[:, 1] ** 2
    spec = KernelSpec(d=3, lam=1e-4)
    return X, y, spec, spec.pack(np.array([2.0, 1.0, 0.5]))


def test_first_step_uses_mean_gradient_over_batches():
    X, y, spec, th0 = _setup()
    k = 4
    res = kernel_flow(X, y, spec, th0, N_f=30, n_steps=1, seed=5, batches_per_step=k)
    rng = np.random.default_rng(5)
    rs, gs = zip(*(rho_and_grad(X, y, th0, spec, *sample_batch(rng, 120, 30, 15)) for _ in range(k)))
    g = np.mean(gs, axis=0)
    expected = Adam(lr=1e-2).step(th0, g)
    np.testing.assert_allclose(res["theta_hist"][1], expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(res["rho_hist"][0], np.mean(rs), rtol=1e-13)


def test_single_batch_constant_matches_manual_loop():
    X, y, spec, th0 = _setup()
    res = kernel_flow(X, y, spec, th0, N_f=30, n_steps=20, seed=9)
    rng = np.random.default_rng(9)
    opt, th = Adam(lr=1e-2), th0.copy()
    for _ in range(20):
        _, g = rho_and_grad(X, y, th, spec, *sample_batch(rng, 120, 30, 15))
        th = opt.step(th, g)
    np.testing.assert_array_equal(res["theta_hist"][-1], th)


def test_cosine_schedule_endpoints():
    X, y, spec, th0 = _setup()
    # with batches_per_step=1 and the same seed, step 0 of cosine uses lr = lr0 exactly
    a = kernel_flow(X, y, spec, th0, N_f=30, n_steps=10, seed=2, lr_schedule="cosine", lr_min=1e-4)
    b = kernel_flow(X, y, spec, th0, N_f=30, n_steps=10, seed=2)
    np.testing.assert_array_equal(a["theta_hist"][1], b["theta_hist"][1])
    # last step uses lr_min: Adam's first-step update has magnitude ~lr per coordinate
    c = kernel_flow(X, y, spec, th0, N_f=30, n_steps=2, seed=2, lr_schedule="cosine", lr_min=1e-4)
    step2 = np.abs(c["theta_hist"][2] - c["theta_hist"][1])
    assert np.all(step2 < 2e-4) and np.all(step2 > 1e-5)
