"""Smoke test of Kernel Flows on 1-D GP data (l* = 0.1). Not an experiment; writes to runs/smoke/.

Prints windowed mean rho and the lengthscale trajectory for both inits and both optimisers,
plus the MLE lengthscale on the same data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor

from kf.flow import kernel_flow
from kf.kernels import KernelSpec, gaussian, lengthscale_to_w, w_to_lengthscale
from kf.mle import fit_mle


def sample_gp_1d(rng, N, l_star, s2, noise_var):
    x = rng.uniform(size=(N, 1))
    C = s2 * gaussian(x, x, lengthscale_to_w(l_star)) + noise_var * np.eye(N)
    L = cho_factor(C, lower=True)[0]
    return x, np.tril(L) @ rng.standard_normal(N)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--out", default="runs/smoke")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    l_star, lam = 0.1, 1e-4
    X, y = sample_gp_1d(rng, 400, l_star, 1.0, 1e-4)
    spec = KernelSpec(d=1, isotropic=True, lam=lam)

    summary = {"config": vars(a) | {"l_star": l_star, "lam": lam, "N": 400, "N_f": 100}, "runs": {}}
    windows = [(0, 100), (a.steps // 2 - 100, a.steps // 2 + 100), (a.steps - 300, a.steps)]
    checkpoints = [0, 100, 300, 1000, 2000, a.steps]
    for opt in ("adam", "nsgd"):
        for l0 in (0.5, 0.02):
            name = f"{opt}_l0_{l0}"
            res = kernel_flow(X, y, spec, spec.pack(lengthscale_to_w(l0)), N_f=100, n_steps=a.steps,
                              opt=opt, seed=a.seed + 1, run_dir=out / name)
            l_hist = w_to_lengthscale(np.exp(res["theta_hist"][:, 0]))
            summary["runs"][name] = {
                "mean_rho": {f"{s}-{e}": float(res["rho_hist"][s:e].mean()) for s, e in windows},
                "l_at_step": {str(t): float(l_hist[t]) for t in checkpoints},
                "l_final": float(w_to_lengthscale(np.exp(res["theta_final"][0]))),
            }
    mle = fit_mle(X, y, spec, n_restarts=5, seed=a.seed)
    summary["mle"] = {"l": float(w_to_lengthscale(np.exp(mle["theta"][0]))), "s2": mle["s2"],
                      "nll": mle["nll"], "restart_l": [float(w_to_lengthscale(np.exp(r["phi"][1])))
                                                       for r in mle["restarts"]]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
