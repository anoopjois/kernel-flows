"""E2: misspecified regression in 5-D with irrelevant inputs.

x ~ U[0,1]^5, f(x) = sin(2 pi x1) + 2 (x2 - 0.5)^2, no noise, lam frozen at 1e-6 for all methods.
N_train = 1000, N_test = 2000, 5 data seeds. Methods:
  iso_median  (a) isotropic, median heuristic
  iso_KF      (b) isotropic KF (same KF settings as (d), init from the median heuristic)
  ard_MLE     (c) ARD MLE (5 restarts)
  ard_KF      (d) ARD KF, N_f = 200, N_c = 100, 5000 steps, all w_d from the median heuristic
  ard_KF_x10, ard_KF_x0.1   addition: ARD KF with all w_d initialised at 10x / 0.1x the median heuristic
Metric: relative test RMSE = RMSE / std(f on the test set). Prediction on all 1000 training points.
For every method also: mean rho over 500 fresh batches (N_f = 200, N_c = 100) at its final theta,
same batches for every method within a seed.

Writes results/e2.json, results/e2_weights.png, results/e2_rmse.png; per-run logs in runs/e2/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kf.data import e2_function  # noqa: E402
from kf.flow import kernel_flow  # noqa: E402
from kf.kernels import KernelSpec, lengthscale_to_w, median_heuristic_lengthscale, w_to_lengthscale  # noqa: E402
from kf.mle import LOG_BOUND, fit_mle  # noqa: E402
from kf.predict import predict, relative_rmse  # noqa: E402
from kf.rho import rho, sample_batch  # noqa: E402

D, LAM, N_TRAIN, N_TEST = 5, 1e-6, 1000, 2000
N_F, N_C = 200, 100
KF_INITS = {"ard_KF": 1.0, "ard_KF_x10": 10.0, "ard_KF_x0.1": 0.1}
METHODS = ["iso_median", "iso_KF", "ard_MLE", "ard_KF", "ard_KF_x10", "ard_KF_x0.1"]
LABELS = {"iso_median": "(a) iso, median", "iso_KF": "(b) iso, KF", "ard_MLE": "(c) ARD, MLE",
          "ard_KF": "(d) ARD, KF (median init)", "ard_KF_x10": "ARD, KF (init x10)",
          "ard_KF_x0.1": "ARD, KF (init x0.1)"}
# reference categorical palette, fixed slot order (light mode); markers as secondary encoding
COLORS = {"ard_KF": "#257de0", "ard_KF_x10": "#f47230", "ard_MLE": "#00b894", "ard_KF_x0.1": "#f2a600",
          "iso_KF": "#ee7fac", "iso_median": "#008a17"}
MARKERS = {"ard_KF": "o", "ard_KF_x10": "^", "ard_MLE": "s", "ard_KF_x0.1": "v", "iso_KF": "D", "iso_median": "P"}
C_TEXT, C_GRID, C_REF = "#333333", "#e6e6e6", "#555555"


def run_seed(job):
    ds, a = job["data_seed"], job["args"]
    t0 = time.time()
    rng = np.random.default_rng(ds)
    X = rng.uniform(size=(N_TRAIN + N_TEST, D))
    f = e2_function(X)
    Xtr, ytr, Xte, fte = X[:N_TRAIN], f[:N_TRAIN], X[N_TRAIN:], f[N_TRAIN:]
    ard = KernelSpec(d=D, lam=LAM)
    iso = KernelSpec(d=D, isotropic=True, lam=LAM)
    l_med = median_heuristic_lengthscale(Xtr)
    w_med = float(lengthscale_to_w(l_med))
    runs = Path(a["runs"])

    w = {"iso_median": np.full(D, w_med)}
    extra = {"iso_median": {"l": l_med}}

    res = kernel_flow(Xtr, ytr, iso, iso.pack(w_med), N_f=N_F, N_c=N_C, n_steps=a["steps"], opt=a["opt"],
                      seed=1000 + ds, run_dir=runs / f"seed{ds}_iso_KF", config={"data_seed": ds, "method": "iso_KF"})
    w["iso_KF"] = np.full(D, np.exp(res["theta_final"][0]))
    extra["iso_KF"] = {"l": float(w_to_lengthscale(w["iso_KF"][0])),
                       "rho_last20pct": float(res["rho_hist"][-a["steps"] // 5:].mean())}

    mle = fit_mle(Xtr, ytr, ard, n_restarts=5, seed=ds)
    w["ard_MLE"] = np.exp(mle["theta"])
    extra["ard_MLE"] = {"s2": mle["s2"], "nll": mle["nll"],
                        "restarts": [{"nll": r["nll"], "w": np.exp(r["phi"][1:]).tolist(), "success": r["success"],
                                      "message": r["message"], "nit": r["nit"]} for r in mle["restarts"]]}

    for name, mult in KF_INITS.items():
        res = kernel_flow(Xtr, ytr, ard, ard.pack(np.full(D, mult * w_med)), N_f=N_F, N_c=N_C, n_steps=a["steps"],
                          opt=a["opt"], seed=1000 + ds, run_dir=runs / f"seed{ds}_{name}",
                          config={"data_seed": ds, "method": name, "init_multiplier": mult})
        w[name] = np.exp(res["theta_final"])
        extra[name] = {"init_multiplier": mult, "rho_last20pct": float(res["rho_hist"][-a["steps"] // 5:].mean()),
                       "traj_w": np.exp(res["theta_hist"][::50]).tolist()}

    brng = np.random.default_rng(ds + 500)
    batches = [sample_batch(brng, N_TRAIN, N_F, N_C) for _ in range(a["rho_batches"])]
    out = {"data_seed": ds, "l_median": l_med, "w_median": w_med, "methods": {}}
    for m in METHODS:
        r = np.array([rho(Xtr, ytr, ard.pack(w[m]), ard, s, c) for s, c in batches])
        out["methods"][m] = {"w": w[m].tolist(),
                             "rel_rmse": relative_rmse(predict(Xtr, ytr, Xte, w[m], LAM), fte),
                             "mean_rho": float(r.mean()), "se_rho": float(r.std(ddof=1) / np.sqrt(r.size)),
                             **extra[m]}
    out["seconds"] = time.time() - t0
    print(f"seed {ds} done in {out['seconds']:.0f}s: " + "  ".join(
        f"{m}={out['methods'][m]['rel_rmse']:.4g}" for m in METHODS), flush=True)
    return out


def summarise(rows):
    s = {}
    for m in METHODS:
        rm = np.array([r["methods"][m]["rel_rmse"] for r in rows])
        rh = np.array([r["methods"][m]["mean_rho"] for r in rows])
        W = np.array([r["methods"][m]["w"] for r in rows])
        s[m] = {"rel_rmse": {"mean": float(rm.mean()), "sd": float(rm.std(ddof=1))},
                "mean_rho": {"mean": float(rh.mean()), "sd": float(rh.std(ddof=1))},
                "w": {"mean": W.mean(axis=0).tolist(), "sd": W.std(axis=0, ddof=1).tolist(),
                      "median": np.median(W, axis=0).tolist(), "min": W.min(axis=0).tolist(),
                      "max": W.max(axis=0).tolist()}}
    return s


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=C_TEXT, labelsize=9)
    ax.grid(True, which="major", axis="y", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_weights(rows, path):
    ms = ["ard_MLE", "ard_KF", "ard_KF_x10", "ard_KF_x0.1"]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    style(ax)
    offs = np.linspace(-0.27, 0.27, len(ms))
    for k, m in enumerate(ms):
        W = np.array([r["methods"][m]["w"] for r in rows])
        for d in range(D):
            x = d + 1 + offs[k]
            ax.scatter(np.full(len(rows), x), W[:, d], s=22, color=COLORS[m], marker=MARKERS[m], alpha=0.55,
                       edgecolors="white", linewidths=0.6, zorder=3, label=LABELS[m] if d == 0 else None)
            ax.plot([x - 0.06, x + 0.06], [np.median(W[:, d])] * 2, color=C_TEXT, linewidth=1.6, zorder=4)
    wm = np.array([r["w_median"] for r in rows])
    ax.axhline(wm.mean(), color=C_REF, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2,
               label=f"median-heuristic w = {wm.mean():.3g} (init of (d))")
    w_floor = float(np.exp(-LOG_BOUND))
    ax.axhline(w_floor, color="#999999", linewidth=0.9, linestyle=":", zorder=2,
               label=f"MLE (L-BFGS-B) lower bound exp(-{LOG_BOUND:g})")
    ax.set_yscale("log")
    ax.set_xticks(range(1, D + 1), [f"w{d + 1}" + ("" if d < 2 else "\n(irrelevant)") for d in range(D)])
    ax.set_ylabel("learned w_d (log scale)", color=C_TEXT)
    ax.set_title(f"E2 learned ARD weights, {len(rows)} seeds (dots = seeds, bar = median)", color=C_TEXT,
                 fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_rmse(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.grid(True, which="major", axis="x", color=C_GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=C_TEXT, labelsize=9)
    ax.set_axisbelow(True)
    for i, m in enumerate(METHODS):
        v = np.array([r["methods"][m]["rel_rmse"] for r in rows])
        yv = len(METHODS) - 1 - i
        ax.scatter(v, np.full(v.size, yv), s=28, color=COLORS[m], marker=MARKERS[m], alpha=0.7,
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.plot([v.mean()] * 2, [yv - 0.25, yv + 0.25], color=C_TEXT, linewidth=1.8, zorder=4)
        ax.annotate(f"mean {v.mean():.3g}", (v.max(), yv), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=C_TEXT)
    ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in reversed(METHODS)])
    ax.set_xscale("log")
    ax.set_xlabel("relative test RMSE = RMSE / std(f_test)  (log scale; dots = seeds, bar = mean)", color=C_TEXT)
    ax.set_title(f"E2 test error, {len(rows)} seeds", color=C_TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="base seed; data seeds are seed .. seed+n_seeds-1")
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--opt", default="adam", choices=["adam", "nsgd"])
    p.add_argument("--rho-batches", type=int, default=500)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs/e2")
    p.add_argument("--plot-only", action="store_true", help="redraw figures from existing results/e2.json")
    a = vars(p.parse_args())
    if a["plot_only"]:
        rows = json.loads((Path(a["results"]) / "e2.json").read_text())["per_seed"]
        plot_weights(rows, Path(a["results"]) / "e2_weights.png")
        plot_rmse(rows, Path(a["results"]) / "e2_rmse.png")
        return
    results, runs = Path(a["results"]), Path(a["runs"])
    results.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    config = a | {"d": D, "lam": LAM, "N_train": N_TRAIN, "N_test": N_TEST, "N_f": N_F, "N_c": N_C,
                  "kf_init_multipliers": KF_INITS, "flow_seed": "1000 + data_seed", "mle_restarts": 5,
                  "mle_seed": "data_seed", "rho_batch_seed": "data_seed + 500",
                  "iso_KF_settings": "same N_f, N_c, steps, optimiser as ard_KF; init from median heuristic",
                  "metric": "RMSE / std(f_test), noise-free f"}
    (runs / "config.json").write_text(json.dumps(config, indent=2))

    jobs = [{"data_seed": a["seed"] + k, "args": a} for k in range(a["n_seeds"])]
    with ProcessPoolExecutor(max_workers=a["workers"]) as ex:
        rows = list(ex.map(run_seed, jobs))

    summary = summarise(rows)
    (results / "e2.json").write_text(json.dumps({"config": config, "summary": summary, "per_seed": rows}, indent=2))
    plot_weights(rows, results / "e2_weights.png")
    plot_rmse(rows, results / "e2_rmse.png")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
