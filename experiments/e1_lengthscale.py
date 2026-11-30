"""E1: KF vs MLE on 1-D GP data (well-specified).

Per data seed: x ~ U[0,1] at 1400 points, y ~ GP(0, Gaussian, l* = 0.1, s2 = 1) + noise var 1e-4
(sampled jointly). First 400 points train, last 1000 are held out.
KF: isotropic, lam frozen at 1e-4, learn log w only, N_f = 100, N_c = 50, 3000 steps,
inits l0 = 0.5 and l0 = 0.02. MLE (5 restarts) on the same training data.
f ~ N(0, K* + 1e-10 I) at all 1400 points (jitter only so the Cholesky succeeds), y = f + eps,
eps ~ N(0, 1e-4 I).
For l*, l_MLE, l_KF(0.5), l_KF(0.02), two held-out errors of the kriging mean on all 400 training
points: rel_rmse = RMSE(f_hat - y_test) / std(y_test) (raw, noisy targets) and
rel_err_f = RMSE(f_hat - f_test) / std(f_test) (noise-free).

Writes results/e1.json, results/e1_landscape.png, results/e1_traj.png; per-run logs in runs/e1/.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kf.data import sample_gp_1d_f_and_y  # noqa: E402
from kf.flow import kernel_flow  # noqa: E402
from kf.kernels import KernelSpec, lengthscale_to_w, w_to_lengthscale  # noqa: E402
from kf.mle import fit_mle  # noqa: E402
from kf.predict import predict, relative_rmse  # noqa: E402
from kf.rho import rho, sample_batch  # noqa: E402

L_STAR, S2, NOISE, LAM = 0.1, 1.0, 1e-4, 1e-4
JITTER = 1e-10  # added to the noise-free covariance only so its Cholesky succeeds
N_TOTAL, N_TRAIN = 1400, 400
N_F, N_C = 100, 50
INITS = (0.5, 0.02)

# reference categorical palette (slots 1-3, light mode) + recessive neutrals
C_KF = {0.5: "#257de0", 0.02: "#f47230"}
C_MLE = "#00b894"
C_REF = "#555555"
C_TEXT = "#333333"
C_GRID = "#e6e6e6"


def load_seed(ds):
    """(Xtr, ytr, Xte, yte, fte) for data seed ds."""
    X, f, y = sample_gp_1d_f_and_y(np.random.default_rng(ds), N_TOTAL, L_STAR, S2, NOISE, JITTER)
    return X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:], f[N_TRAIN:]


def errors(Xtr, ytr, Xte, yte, fte, l):
    """(rel_rmse vs noisy y_test, rel_err_f vs noise-free f_test) of the kriging mean with lengthscale l."""
    fh = predict(Xtr, ytr, Xte, lengthscale_to_w(l), LAM)
    return relative_rmse(fh, yte), relative_rmse(fh, fte)


def stats(v, ref=None):
    v = np.asarray(v, dtype=float)
    out = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "median": float(np.median(v)),
           "min": float(v.min()), "max": float(v.max())}
    if ref is not None:
        out["bias_vs_l_star"] = float(v.mean() - ref)
    return out


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=C_TEXT, labelsize=9)
    ax.grid(True, which="major", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="base seed; data seeds are seed .. seed+n_seeds-1")
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--opt", default="adam", choices=["adam", "nsgd"])
    p.add_argument("--landscape-batches", type=int, default=500)
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs/e1")
    a = p.parse_args()

    results, runs = Path(a.results), Path(a.runs)
    results.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    spec = KernelSpec(d=1, isotropic=True, lam=LAM)
    config = vars(a) | {"l_star": L_STAR, "s2": S2, "noise_var": NOISE, "lam": LAM, "N_total": N_TOTAL,
                        "N_train": N_TRAIN, "N_test": N_TOTAL - N_TRAIN, "N_f": N_F, "N_c": N_C,
                        "inits": list(INITS), "flow_seed": "1000 + data_seed", "mle_restarts": 5,
                        "jitter_f_cholesky": JITTER,
                        "rel_rmse": "RMSE(f_hat - y_test) / std(y_test), noisy held-out y",
                        "rel_err_f": "RMSE(f_hat - f_test) / std(f_test), noise-free held-out f"}
    (runs / "config.json").write_text(json.dumps(config, indent=2))

    per_seed, traj, data0 = [], {l0: [] for l0 in INITS}, None
    for k in range(a.n_seeds):
        ds = a.seed + k
        Xtr, ytr, Xte, yte, fte = load_seed(ds)
        if k == 0:
            data0 = (Xtr, ytr)
        rec = {"data_seed": ds, "l_KF": {}, "side_of_l_star": {}, "rel_rmse": {}, "rel_err_f": {}}
        for l0 in INITS:
            res = kernel_flow(Xtr, ytr, spec, spec.pack(lengthscale_to_w(l0)), N_f=N_F, N_c=N_C,
                              n_steps=a.steps, opt=a.opt, seed=1000 + ds,
                              run_dir=runs / f"seed{ds}_l0_{l0}", config={"data_seed": ds, "l0": l0})
            l_kf = float(w_to_lengthscale(np.exp(res["theta_final"][0])))
            rec["l_KF"][str(l0)] = l_kf
            rec["side_of_l_star"][str(l0)] = "above" if l_kf > L_STAR else "below"
            traj[l0].append(w_to_lengthscale(np.exp(res["theta_hist"][::10, 0])))
        mle = fit_mle(Xtr, ytr, spec, n_restarts=5, seed=ds)
        rec["l_MLE"] = float(w_to_lengthscale(np.exp(mle["theta"][0])))
        rec["s2_MLE"] = mle["s2"]
        for name, l in [("l_star", L_STAR), ("MLE", rec["l_MLE"])] + [(f"KF_l0_{l0}", rec["l_KF"][str(l0)])
                                                                      for l0 in INITS]:
            rec["rel_rmse"][name], rec["rel_err_f"][name] = errors(Xtr, ytr, Xte, yte, fte, l)
        per_seed.append(rec)
        print(f"seed {ds:2d}: l_KF(0.5)={rec['l_KF']['0.5']:.4g} l_KF(0.02)={rec['l_KF']['0.02']:.4g} "
              f"l_MLE={rec['l_MLE']:.4g} | rmse l*={rec['rel_rmse']['l_star']:.4g} "
              f"MLE={rec['rel_rmse']['MLE']:.4g} KF0.5={rec['rel_rmse']['KF_l0_0.5']:.4g} "
              f"KF0.02={rec['rel_rmse']['KF_l0_0.02']:.4g} | err_f l*={rec['rel_err_f']['l_star']:.4g} "
              f"MLE={rec['rel_err_f']['MLE']:.4g}", flush=True)

    summary = {"lengthscale": {f"KF_l0_{l0}": stats([r["l_KF"][str(l0)] for r in per_seed], L_STAR)
                               for l0 in INITS},
               "rel_rmse": {}, "rel_err_f": {}, "side_counts": {}}
    summary["lengthscale"]["MLE"] = stats([r["l_MLE"] for r in per_seed], L_STAR)
    for name in ["l_star", "MLE"] + [f"KF_l0_{l0}" for l0 in INITS]:
        summary["rel_rmse"][name] = stats([r["rel_rmse"][name] for r in per_seed])
        summary["rel_err_f"][name] = stats([r["rel_err_f"][name] for r in per_seed])
    for l0 in INITS:
        sides = [r["side_of_l_star"][str(l0)] for r in per_seed]
        summary["side_counts"][f"KF_l0_{l0}"] = {"above": sides.count("above"), "below": sides.count("below")}

    # landscape on the first data seed's training set; common batches for every grid point
    Xtr, ytr = data0
    grid = np.geomspace(0.01, 1.0, 60)
    brng = np.random.default_rng(a.seed + 500)
    batches = [sample_batch(brng, N_TRAIN, N_F, N_C) for _ in range(a.landscape_batches)]
    R = np.array([[rho(Xtr, ytr, spec.pack(lengthscale_to_w(l)), spec, s, c) for s, c in batches] for l in grid])
    landscape = {"data_seed": a.seed, "batch_seed": a.seed + 500, "n_batches": a.landscape_batches,
                 "l": grid.tolist(), "mean_rho": R.mean(axis=1).tolist(),
                 "se_rho": (R.std(axis=1, ddof=1) / np.sqrt(R.shape[1])).tolist()}

    # merge: keep keys other scripts (e1_diagnostics.py) have added to e1.json
    path = results / "e1.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update({"config": config, "summary": summary, "per_seed": per_seed, "landscape": landscape})
    path.write_text(json.dumps(out, indent=2))

    # ---- e1_landscape.png
    r0 = per_seed[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    style(ax)
    m, se = R.mean(axis=1), R.std(axis=1, ddof=1) / np.sqrt(R.shape[1])
    ax.fill_between(grid, m - 2 * se, m + 2 * se, color="#bbbbbb", alpha=0.5, linewidth=0, label="±2 SE")
    ax.plot(grid, m, color="#222222", linewidth=2, label=f"E[rho] ({a.landscape_batches} batches)")
    ax.axhline(0.5, color=C_REF, linewidth=1.2, linestyle=(0, (4, 3)), label="rho = 1/2")
    ax.axvline(L_STAR, color=C_REF, linewidth=1.2, linestyle=":", label=f"l* = {L_STAR}")
    for l0 in INITS:
        ax.axvline(r0["l_KF"][str(l0)], color=C_KF[l0], linewidth=2,
                   label=f"l_KF (init {l0}) = {r0['l_KF'][str(l0)]:.3g}")
    ax.axvline(r0["l_MLE"], color=C_MLE, linewidth=2, linestyle=(0, (6, 2)), label=f"l_MLE = {r0['l_MLE']:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("lengthscale l", color=C_TEXT)
    ax.set_ylabel("mean rho over batches", color=C_TEXT)
    ax.set_title(f"E1 rho landscape, data seed {a.seed} (grid 0.01-1, 60 points)", color=C_TEXT, fontsize=11,
                 loc="left")
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(results / "e1_landscape.png")
    plt.close(fig)

    # ---- e1_traj.png
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    style(ax)
    steps = np.arange(0, a.steps + 1, 10)
    for l0 in INITS:
        for i, tr in enumerate(traj[l0]):
            ax.plot(steps, tr, color=C_KF[l0], linewidth=0.8, alpha=0.35,
                    label=f"KF, init l0 = {l0} ({a.n_seeds} seeds)" if i == 0 else None)
    ax.axhline(L_STAR, color=C_REF, linewidth=1.2, linestyle=":", label=f"l* = {L_STAR}")
    ax.set_yscale("log")
    ax.set_xlabel("step", color=C_TEXT)
    ax.set_ylabel("lengthscale l (log scale)", color=C_TEXT)
    ax.set_title(f"E1 KF trajectories ({a.opt}, lr 1e-2)", color=C_TEXT, fontsize=11, loc="left")
    leg = ax.legend(fontsize=8, frameon=False, loc="best")
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.tight_layout()
    fig.savefig(results / "e1_traj.png")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
