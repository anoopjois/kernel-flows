"""Test 7: under the true kernel, rho ~ Beta((N_f - N_c)/2, N_c/2).

With Theta equal to the covariance of y_f, y_f^T Theta^{-1} y_f = y_c^T Theta_c^{-1} y_c + (Schur part),
independent chi^2(N_c) and chi^2(N_f - N_c), so 1 - rho ~ Beta(N_c/2, (N_f - N_c)/2).

Each of the 50,000 batches uses a fresh GP sample. rho only sees the N_f batch points, so the sample
is drawn directly at N_f uniform points (same distribution as drawing at N points and subsampling).
Marked slow (~75 s): skipped by default, run with `pytest -m slow` or `pytest -m ""`.
"""
import numpy as np
import pytest
from scipy import stats

from kf.data import sample_gp_1d
from kf.kernels import KernelSpec, lengthscale_to_w
from kf.rho import rho, sample_batch

L_STAR, LAM, N_F, N_C, N_BATCHES = 0.1, 1e-4, 100, 50, 50_000


@pytest.mark.slow
def test7_rho_beta_under_true_kernel():
    rng = np.random.default_rng(7)
    spec = KernelSpec(d=1, isotropic=True, lam=LAM)
    theta = spec.pack(lengthscale_to_w(L_STAR))
    vals = np.empty(N_BATCHES)
    for k in range(N_BATCHES):
        X, y = sample_gp_1d(rng, N_F, L_STAR, 1.0, LAM)  # covariance = k_{l*} + lam I = Theta
        s_f, c = sample_batch(rng, N_F, N_F, N_C)  # batch = all N_F points; s_c drawn from it
        vals[k] = rho(X, y, theta, spec, s_f, c)
    a, b = (N_F - N_C) / 2, N_C / 2
    mean, sd = vals.mean(), vals.std(ddof=1)
    se = sd / np.sqrt(N_BATCHES)
    ks = stats.kstest(vals, stats.beta(a, b).cdf)
    print(f"\n[test 7] mean rho = {mean:.5f} (target 0.5, se {se:.5f}, z = {(mean - 0.5) / se:+.2f}); "
          f"sd = {sd:.5f} (Beta sd {stats.beta(a, b).std():.5f}); KS vs Beta({a:g},{b:g}): "
          f"D = {ks.statistic:.4f}, p = {ks.pvalue:.4f}")
    assert abs(mean - 0.5) < 3 * se
    assert ks.pvalue > 0.01
