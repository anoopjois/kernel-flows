"""One-off numerical check at E2 conditioning (not part of the test suite).

ARD, d = 5, lam frozen at 1e-6, N_f = 200 (N_c = 100), all w_d from the isotropic median heuristic
on N_train = 1000 points. Reports cond(Theta), whether Cholesky succeeds, and analytic vs central
finite-difference rho gradient (h = 1e-4). No jitter: a Cholesky failure is reported, not fixed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgError, cho_factor

from kf.kernels import KernelSpec, lengthscale_to_w, median_heuristic_lengthscale, theta_matrix
from kf.rho import rho, rho_and_grad_from_theta, sample_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-batches", type=int, default=5)
    p.add_argument("--h", type=float, default=1e-4)
    p.add_argument("--out", default="runs/e2_conditioning")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    d, N, N_f, lam = 5, 1000, 200, 1e-6
    X = rng.uniform(size=(N, d))
    y = np.sin(2 * np.pi * X[:, 0]) + 2 * (X[:, 1] - 0.5) ** 2
    l_med = median_heuristic_lengthscale(X)
    spec = KernelSpec(d=d, lam=lam)
    theta = spec.pack(np.full(d, lengthscale_to_w(l_med)))

    report = {"config": vars(a) | {"d": d, "N": N, "N_f": N_f, "lam": lam},
              "l_median": l_med, "w_median": float(lengthscale_to_w(l_med)), "batches": []}
    for b in range(a.n_batches):
        s_f, c = sample_batch(rng, N, N_f)
        Theta, dTheta = theta_matrix(X[s_f], theta, spec)
        eig = np.linalg.eigvalsh(Theta)
        entry = {"cond_2": float(np.linalg.cond(Theta)), "eig_min": float(eig[0]), "eig_max": float(eig[-1])}
        try:
            cho_factor(Theta, lower=True)
            cho_factor(Theta[np.ix_(c, c)], lower=True)
            entry["cholesky_ok"] = True
        except LinAlgError as e:
            entry["cholesky_ok"] = False
            entry["cholesky_error"] = str(e)
            report["batches"].append(entry)
            print(f"batch {b}: Cholesky FAILED: {e}")
            break
        r, g = rho_and_grad_from_theta(Theta, dTheta, y[s_f], c)
        g_fd = np.empty_like(theta)
        for i in range(d):
            e = np.zeros(d)
            e[i] = a.h
            g_fd[i] = (rho(X, y, theta + e, spec, s_f, c) - rho(X, y, theta - e, spec, s_f, c)) / (2 * a.h)
        rel = np.abs(g - g_fd) / np.abs(g)
        entry |= {"rho": r, "grad": g.tolist(), "grad_fd": g_fd.tolist(), "rel_err": rel.tolist(),
                  "max_rel_err": float(rel.max())}
        report["batches"].append(entry)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(report, indent=2))
    print(f"l_median = {l_med:.4f}, w = {report['w_median']:.4f}")
    for b, e in enumerate(report["batches"]):
        if not e["cholesky_ok"]:
            continue
        print(f"batch {b}: cond = {e['cond_2']:.3e}  eig_min = {e['eig_min']:.3e}  eig_max = {e['eig_max']:.3e}  "
              f"chol ok  rho = {e['rho']:.4f}  max rel grad err = {e['max_rel_err']:.3e}")
        print("   grad    = " + "  ".join(f"{v:+.4e}" for v in e["grad"]))
        print("   grad_fd = " + "  ".join(f"{v:+.4e}" for v in e["grad_fd"]))


if __name__ == "__main__":
    main()
