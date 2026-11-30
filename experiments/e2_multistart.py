"""E2 multi-start ARD KF. Must run after experiments/e2_ard.py; adds key "multistart" to results/e2.json.

Per data seed, n_restarts ARD-KF runs with (d) settings (N_f 200, N_c 100, 5000 Adam steps, lr 1e-2,
flow seed 1000 + data_seed as in (d), so restarts of one seed differ only in their init). Init: log w_d
drawn independently per dimension, uniform in [log(lo * w_med), log(hi * w_med)], w_med the
median-heuristic value; init rng = default_rng([init_seed, data_seed]).
Per restart: final w (mean theta over the last 20% of steps), mean rho over the same 500 batches as
e2_ard.py (seed data_seed + 500), test RMSE. Per seed: lowest-mean-rho restart (selected by rho),
lowest-RMSE restart (oracle), number with mean rho < rho_threshold, Spearman(mean rho, test RMSE).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats as sps  # noqa: E402

from e2_ard import D, LAM, N_C, N_F, N_TRAIN  # noqa: E402
from e2_diagnostics import load, summ  # noqa: E402
from kf.flow import kernel_flow  # noqa: E402
from kf.kernels import KernelSpec, lengthscale_to_w, median_heuristic_lengthscale  # noqa: E402
from kf.predict import predict, relative_rmse  # noqa: E402
from kf.rho import rho, sample_batch  # noqa: E402

KEY = "multistart"


def init_ws(ds, a):
    Xtr = load(ds)[0]
    w_med = float(lengthscale_to_w(median_heuristic_lengthscale(Xtr)))
    rng = np.random.default_rng([a["init_seed"], ds])
    logw = rng.uniform(np.log(a["lo"] * w_med), np.log(a["hi"] * w_med), size=(a["n_restarts"], D))
    return w_med, np.exp(logw)


def run_job(job):
    ds, r, a = job["data_seed"], job["restart"], job["args"]
    t0 = time.time()
    Xtr, ytr, Xte, fte = load(ds)
    spec = KernelSpec(d=D, lam=LAM)
    w0 = np.array(job["w0"])
    res = kernel_flow(Xtr, ytr, spec, np.log(w0), N_f=N_F, N_c=N_C, n_steps=a["steps"], opt="adam",
                      lr=a["lr"], seed=1000 + ds, run_dir=Path(a["runs"]) / f"seed{ds}_restart{r:02d}",
                      config={"data_seed": ds, "restart": r, "method": "kf_multistart"})
    brng = np.random.default_rng(ds + 500)
    batches = [sample_batch(brng, N_TRAIN, N_F, N_C) for _ in range(a["rho_batches"])]
    th = res["theta_final"]
    rr = np.array([rho(Xtr, ytr, th, spec, s, c) for s, c in batches])
    w = np.exp(th)
    out = {"data_seed": ds, "restart": r, "w0": w0.tolist(), "w": w.tolist(),
           "rel_rmse": relative_rmse(predict(Xtr, ytr, Xte, w, LAM), fte),
           "mean_rho": float(rr.mean()), "se_rho": float(rr.std(ddof=1) / np.sqrt(rr.size)),
           "seconds": time.time() - t0}
    print(f"seed {ds} restart {r:2d}: rho {out['mean_rho']:.4f} rmse {out['rel_rmse']:.4g} ({out['seconds']:.0f}s)",
          flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="must match the E2 base seed in results/e2.json")
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--n-restarts", type=int, default=20)
    p.add_argument("--init-seed", type=int, default=3000, help="init rng = default_rng([init_seed, data_seed])")
    p.add_argument("--lo", type=float, default=0.01)
    p.add_argument("--hi", type=float, default=100.0)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--rho-batches", type=int, default=500)
    p.add_argument("--rho-threshold", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs/e2_multistart")
    p.add_argument("--replace", action="store_true", help=f"replace key {KEY!r} if present")
    a = vars(p.parse_args())

    path = Path(a["results"]) / "e2.json"
    e2 = json.loads(path.read_text())
    for k in ("seed", "n_seeds", "steps", "rho_batches"):
        if e2["config"][k] != a[k]:
            raise SystemExit(f"--{k.replace('_', '-')} = {a[k]} does not match e2.json ({e2['config'][k]})")
    if KEY in e2 and not a["replace"]:
        raise SystemExit(f"e2.json already has {KEY!r}; use --replace")
    by_seed = {r["data_seed"]: r for r in e2["per_seed"]}
    for ds in by_seed:  # regenerated data must match e2_ard.py
        Xtr, ytr, Xte, fte = load(ds)
        w = np.array(by_seed[ds]["methods"]["iso_median"]["w"])
        if abs(relative_rmse(predict(Xtr, ytr, Xte, w, LAM), fte) - by_seed[ds]["methods"]["iso_median"]["rel_rmse"]) > 1e-12:
            raise SystemExit(f"seed {ds}: regenerated data does not match e2.json")

    Path(a["runs"]).mkdir(parents=True, exist_ok=True)
    config = a | {"N_f": N_F, "N_c": N_C, "lam": LAM, "flow_seed": "1000 + data_seed (as (d))",
                  "rho_batch_seed": "data_seed + 500 (same batches as e2_ard.py)",
                  "init": "log w_d ~ U[log(lo w_med), log(hi w_med)] iid per dimension"}
    (Path(a["runs"]) / "config.json").write_text(json.dumps(config, indent=2))

    seeds = sorted(by_seed)
    jobs, w_meds = [], {}
    for ds in seeds:
        w_meds[ds], W0 = init_ws(ds, a)
        jobs += [{"data_seed": ds, "restart": r, "w0": W0[r].tolist(), "args": a} for r in range(a["n_restarts"])]
    with ProcessPoolExecutor(max_workers=a["workers"]) as ex:
        rows = list(ex.map(run_job, jobs))

    per_seed = []
    for ds in seeds:
        rs = sorted([r for r in rows if r["data_seed"] == ds], key=lambda r: r["restart"])
        rho_v = np.array([r["mean_rho"] for r in rs])
        rm_v = np.array([r["rel_rmse"] for r in rs])
        sp = sps.spearmanr(rho_v, rm_v)
        b, o = rs[int(rho_v.argmin())], rs[int(rm_v.argmin())]
        pick = lambda r: {k: r[k] for k in ("restart", "w0", "w", "rel_rmse", "mean_rho", "se_rho")}  # noqa: E731
        per_seed.append({"data_seed": ds, "w_median_heuristic": w_meds[ds], "restarts": rs,
                         "select_by_rho": pick(b), "oracle_rmse": pick(o),
                         "n_rho_below_threshold": int((rho_v < a["rho_threshold"]).sum()),
                         "spearman_rho_rmse": {"r": float(sp.statistic), "p": float(sp.pvalue)},
                         "select_is_oracle": b["restart"] == o["restart"],
                         "mle_rel_rmse": by_seed[ds]["methods"]["ard_MLE"]["rel_rmse"]})
    sp_r = [s["spearman_rho_rmse"]["r"] for s in per_seed]
    summary = {"select_by_rho": summ([s["select_by_rho"] for s in per_seed]),
               "oracle_rmse": summ([s["oracle_rmse"] for s in per_seed]),
               "all_restarts": summ([r for s in per_seed for r in s["restarts"]]),
               "n_rho_below_threshold_per_seed": [s["n_rho_below_threshold"] for s in per_seed],
               "n_rho_below_threshold_total": int(sum(s["n_rho_below_threshold"] for s in per_seed)),
               "n_restarts_total": len(rows),
               "spearman_r_per_seed": sp_r,
               "spearman_r_median": float(np.median(sp_r)), "spearman_r_min": float(min(sp_r)),
               "spearman_r_max": float(max(sp_r)),
               "n_select_is_oracle": int(sum(s["select_is_oracle"] for s in per_seed)),
               "select_by_rho_ratio_to_mle": [s["select_by_rho"]["rel_rmse"] / s["mle_rel_rmse"] for s in per_seed]}

    e2 = json.loads(path.read_text())
    e2[KEY] = {"config": config, "per_seed": per_seed, "summary": summary}
    path.write_text(json.dumps(e2, indent=2))

    for s in per_seed:
        b, o = s["select_by_rho"], s["oracle_rmse"]
        print(f"seed {s['data_seed']}: by rho #{b['restart']} rho {b['mean_rho']:.4f} rmse {b['rel_rmse']:.4g} "
              f"w {' '.join(f'{x:.3g}' for x in b['w'])} | oracle #{o['restart']} rmse {o['rel_rmse']:.4g} "
              f"rho {o['mean_rho']:.4f} | n(rho<{a['rho_threshold']}) {s['n_rho_below_threshold']} | "
              f"spearman {s['spearman_rho_rmse']['r']:.3f} (p {s['spearman_rho_rmse']['p']:.2g}) | MLE {s['mle_rel_rmse']:.4g}")


if __name__ == "__main__":
    main()
