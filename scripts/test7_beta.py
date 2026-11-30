"""Test 7 statistics, saved to results/test7.json so the README can quote them.

Same computation and random stream as tests/test_beta.py (seed 7, 50,000 batches): under the true
kernel rho ~ Beta((N_f - N_c)/2, N_c/2). Writes mean, sd, standard error, z, KS statistic and p-value.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from kf.data import sample_gp_1d
from kf.kernels import KernelSpec, lengthscale_to_w
from kf.rho import rho, sample_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--n-batches", type=int, default=50_000)
    p.add_argument("--l-star", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=1e-4)
    p.add_argument("--N-f", type=int, default=100)
    p.add_argument("--N-c", type=int, default=50)
    p.add_argument("--results", default="results")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    spec = KernelSpec(d=1, isotropic=True, lam=a.lam)
    theta = spec.pack(lengthscale_to_w(a.l_star))
    vals = np.empty(a.n_batches)
    for k in range(a.n_batches):
        X, y = sample_gp_1d(rng, a.N_f, a.l_star, 1.0, a.lam)
        s_f, c = sample_batch(rng, a.N_f, a.N_f, a.N_c)
        vals[k] = rho(X, y, theta, spec, s_f, c)
    al, be = (a.N_f - a.N_c) / 2, a.N_c / 2
    mean, sd = float(vals.mean()), float(vals.std(ddof=1))
    se = sd / np.sqrt(a.n_batches)
    ks = stats.kstest(vals, stats.beta(al, be).cdf)
    out = {"config": vars(a), "beta_a": al, "beta_b": be, "mean": mean, "sd": sd, "se": float(se),
           "z": float((mean - 0.5) / se), "beta_mean": float(stats.beta(al, be).mean()),
           "beta_sd": float(stats.beta(al, be).std()), "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue)}
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / "test7.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
