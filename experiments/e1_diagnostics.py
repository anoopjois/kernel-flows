"""E1 diagnostics: is rho uninformative about l* (A), or does its minimum track l* inside a
multimodal landscape that traps local descent (B)?

1. Landscape for every data seed on a log grid 0.002..2 (80 points), 500 batches each; argmin per seed.
2. KF from l0 = l* = 0.1.
3. "Global KF": KF from each seed's landscape argmin (grid value).

Uses the same data seeds, flow seeds and KF settings as experiments/e1_lengthscale.py, and must run
after it: it reads results/e1.json, checks that the regenerated data matches (held-out RMSE at l*
reproduced exactly), and adds new keys without touching existing ones.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from e1_lengthscale import (C_GRID, C_KF, C_MLE, C_REF, C_TEXT, L_STAR, LAM, N_C, N_F, N_TOTAL,  # noqa: E402
                            N_TRAIN, NOISE, S2, stats, style)
from kf.data import sample_gp_1d  # noqa: E402
from kf.flow import kernel_flow  # noqa: E402
from kf.kernels import KernelSpec, lengthscale_to_w, w_to_lengthscale  # noqa: E402
from kf.predict import predict, relative_rmse  # noqa: E402
from kf.rho import rho, sample_batch  # noqa: E402

NEW_KEYS = ("diagnostics_config", "landscape_all", "kf_init_l_star", "kf_global")


def run_seed(job):
    ds, a = job["data_seed"], job["args"]
    spec = KernelSpec(d=1, isotropic=True, lam=LAM)
    X, y = sample_gp_1d(np.random.default_rng(ds), N_TOTAL, L_STAR, S2, NOISE)
    Xtr, ytr, Xte, yte = X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:]

    def rmse(l):
        return relative_rmse(predict(Xtr, ytr, Xte, lengthscale_to_w(l), LAM), yte)

    out = {"data_seed": ds, "rmse_l_star_check": rmse(L_STAR)}

    grid = np.geomspace(a["grid_min"], a["grid_max"], a["grid_n"])
    brng = np.random.default_rng(ds + 500)
    batches = [sample_batch(brng, N_TRAIN, N_F, N_C) for _ in range(a["landscape_batches"])]
    R = np.array([[rho(Xtr, ytr, spec.pack(lengthscale_to_w(l)), spec, s, c) for s, c in batches] for l in grid])
    m = R.mean(axis=1)
    se = R.std(axis=1, ddof=1) / np.sqrt(R.shape[1])
    i = int(m.argmin())
    out["landscape"] = {"mean_rho": m.tolist(), "se_rho": se.tolist(), "argmin_l": float(grid[i]),
                        "argmin_over_l_star": float(grid[i] / L_STAR), "min_mean_rho": float(m[i]),
                        "min_se_rho": float(se[i]), "argmin_at_grid_edge": i in (0, len(grid) - 1)}

    for key, l0 in (("init_l_star", L_STAR), ("init_argmin", float(grid[i]))):
        res = kernel_flow(Xtr, ytr, spec, spec.pack(lengthscale_to_w(l0)), N_f=N_F, N_c=N_C,
                          n_steps=a["steps"], opt=a["opt"], seed=1000 + ds,
                          run_dir=Path(a["runs"]) / f"seed{ds}_{key}",
                          config={"data_seed": ds, "l0": l0, "diagnostic": key})
        l_kf = float(w_to_lengthscale(np.exp(res["theta_final"][0])))
        out[key] = {"l0": l0, "l_KF": l_kf, "side_of_l_star": "above" if l_kf > L_STAR else "below",
                    "rel_rmse": rmse(l_kf),
                    "traj_l": w_to_lengthscale(np.exp(res["theta_hist"][::10, 0])).tolist()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="must match the E1 base seed in results/e1.json")
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--opt", default="adam", choices=["adam", "nsgd"])
    p.add_argument("--grid-min", type=float, default=0.002)
    p.add_argument("--grid-max", type=float, default=2.0)
    p.add_argument("--grid-n", type=int, default=80)
    p.add_argument("--landscape-batches", type=int, default=500)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs/e1_diag")
    p.add_argument("--replace", action="store_true",
                   help="replace this script's own keys if present (never touches E1's keys)")
    a = vars(p.parse_args())

    path = Path(a["results"]) / "e1.json"
    e1 = json.loads(path.read_text())
    for k in ("seed", "n_seeds", "steps", "opt"):
        if e1["config"][k] != a[k]:
            raise SystemExit(f"--{k} = {a[k]} does not match e1.json config ({e1['config'][k]})")
    clash = [k for k in NEW_KEYS if k in e1]
    if clash and not a["replace"]:
        raise SystemExit(f"e1.json already has {clash}; refusing to overwrite")
    Path(a["runs"]).mkdir(parents=True, exist_ok=True)
    config = a | {"batch_seed": "data_seed + 500", "flow_seed": "1000 + data_seed (same as E1)"}
    (Path(a["runs"]) / "config.json").write_text(json.dumps(config, indent=2))

    jobs = [{"data_seed": a["seed"] + k, "args": a} for k in range(a["n_seeds"])]
    with ProcessPoolExecutor(max_workers=a["workers"]) as ex:
        rows = list(ex.map(run_seed, jobs))

    by_seed = {r["data_seed"]: r for r in e1["per_seed"]}
    for r in rows:
        ref = by_seed[r["data_seed"]]["rel_rmse"]["l_star"]
        if abs(r["rmse_l_star_check"] - ref) > 1e-12:
            raise SystemExit(f"seed {r['data_seed']}: regenerated data does not match E1 ({r['rmse_l_star_check']} vs {ref})")

    grid = np.geomspace(a["grid_min"], a["grid_max"], a["grid_n"])
    arg = np.array([r["landscape"]["argmin_l"] for r in rows])
    ratio = arg / L_STAR

    def med_iqr(v):
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        return {"median": float(q50), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}

    M = np.array([r["landscape"]["mean_rho"] for r in rows])
    landscape_all = {
        "grid_l": grid.tolist(), "n_batches": a["landscape_batches"],
        "per_seed": [{"data_seed": r["data_seed"]} | {k: v for k, v in r["landscape"].items()} for r in rows],
        "argmin_l": med_iqr(arg), "argmin_over_l_star": med_iqr(ratio),
        "n_argmin_at_grid_edge": int(sum(r["landscape"]["argmin_at_grid_edge"] for r in rows)),
        "mean_curve": M.mean(axis=0).tolist(),
        "mean_curve_argmin_l": float(grid[M.mean(axis=0).argmin()]),
        "mean_curve_min": float(M.mean(axis=0).min()),
        "n_argmin_above_l_star": int((arg > L_STAR).sum()),
        "n_argmin_below_l_star": int((arg < L_STAR).sum()),
        "seeds_argmin_below_l_star": [r["data_seed"] for r in rows if r["landscape"]["argmin_l"] < L_STAR],
    }

    def kf_block(key):
        per = [{"data_seed": r["data_seed"]} | {k: v for k, v in r[key].items() if k != "traj_l"} for r in rows]
        ls = [x["l_KF"] for x in per]
        sides = [x["side_of_l_star"] for x in per]
        blk = {"per_seed": per, "l_KF": stats(ls, L_STAR),
               "side_counts": {"above": sides.count("above"), "below": sides.count("below")},
               "rel_rmse": stats([x["rel_rmse"] for x in per])}
        return blk

    kf_global = kf_block("init_argmin")
    kf_global["rel_rmse_MLE_same_seeds"] = stats([by_seed[r["data_seed"]]["rel_rmse"]["MLE"] for r in rows])
    kf_global["l_MLE_same_seeds"] = stats([by_seed[r["data_seed"]]["l_MLE"] for r in rows], L_STAR)
    for x in kf_global["per_seed"]:
        x["l_MLE"] = by_seed[x["data_seed"]]["l_MLE"]
        x["rel_rmse_MLE"] = by_seed[x["data_seed"]]["rel_rmse"]["MLE"]
    kf_global["n_rel_rmse_worse_than_MLE"] = int(sum(x["rel_rmse"] > x["rel_rmse_MLE"] for x in kf_global["per_seed"]))
    kf_global["max_rel_move_from_init"] = float(max(abs(x["l_KF"] - x["l0"]) / x["l0"] for x in kf_global["per_seed"]))

    e1 = json.loads(path.read_text())  # re-read right before writing
    e1.update({"diagnostics_config": config, "landscape_all": landscape_all,
               "kf_init_l_star": kf_block("init_l_star"), "kf_global": kf_global})
    path.write_text(json.dumps(e1, indent=2))

    # ---- e1_landscape_all.png
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    style(ax)
    for i, (row, r) in enumerate(zip(M, rows)):
        ax.plot(grid, row, color="#7a7a7a", linewidth=0.7, alpha=0.35,
                label=f"E[rho], each of {len(rows)} data seeds" if i == 0 else None)
        j = int(np.argmin(row))
        ax.plot(grid[j], row[j], "o", color="#7a7a7a", markersize=3.5, alpha=0.7,
                label="per-seed argmin" if i == 0 else None)
    ax.plot(grid, M.mean(axis=0), color="#222222", linewidth=2.2, label="mean over seeds")
    ax.axhline(0.5, color=C_REF, linewidth=1.2, linestyle=(0, (4, 3)), label="rho = 1/2")
    ax.axvline(L_STAR, color=C_REF, linewidth=1.2, linestyle=":", label=f"l* = {L_STAR}")
    ax.set_xscale("log")
    ax.set_xlabel("lengthscale l", color=C_TEXT)
    ax.set_ylabel(f"mean rho over {a['landscape_batches']} batches", color=C_TEXT)
    ax.set_title(f"E1 rho landscapes, {len(rows)} data seeds (grid {a['grid_min']:g}-{a['grid_max']:g}, "
                 f"{a['grid_n']} points)", color=C_TEXT, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(Path(a["results"]) / "e1_landscape_all.png")
    plt.close(fig)

    # console summary
    print("argmin_l:", landscape_all["argmin_l"])
    print("argmin/l*:", landscape_all["argmin_over_l_star"], "edge:", landscape_all["n_argmin_at_grid_edge"])
    for k in ("kf_init_l_star", "kf_global"):
        print(k, json.dumps({kk: e1[k][kk] for kk in e1[k] if kk != "per_seed"}, indent=1))
    for r in rows:
        print(f"seed {r['data_seed']:2d}: argmin {r['landscape']['argmin_l']:.4g} "
              f"(min {r['landscape']['min_mean_rho']:.4f}) | from l*: {r['init_l_star']['l_KF']:.4g} | "
              f"global: {r['init_argmin']['l_KF']:.4g} rmse {r['init_argmin']['rel_rmse']:.4g} "
              f"| MLE rmse {by_seed[r['data_seed']]['rel_rmse']['MLE']:.4g}")


if __name__ == "__main__":
    main()
