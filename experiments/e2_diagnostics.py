"""E2 diagnostics. Must run after experiments/e2_ard.py; extends results/e2.json (new keys only).

a. kf_from_mle: ARD KF started at each seed's MLE theta (log w from e2.json), same settings as (d)
   (N_f 200, N_c 100, 5000 steps, Adam lr 1e-2, flow seed 1000 + data_seed). w, mean rho over 500
   batches and test RMSE at steps 0, 1000, 5000 (iterate theta_t) and at the final estimate
   (mean theta over the last 20% of steps).
b. kf_vr: variance-reduced ARD KF: rho gradient averaged over 20 fresh batches per step, Adam with
   lr cosine-decayed 1e-2 -> 1e-4, 3000 steps, from the median, x10 and x0.1 inits. Final w, mean rho,
   test RMSE (final estimate = mean over the last 20% of steps, as everywhere; last iterate also kept).

Mean rho uses the same 500 batches as e2_ard.py (seed data_seed + 500), so values are comparable.
Checks: regenerated data reproduces e2.json's iso_median RMSE; kf_from_mle at step 0 reproduces
ard_MLE's RMSE and mean rho.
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

from e2_ard import D, KF_INITS, LAM, N_C, N_F, N_TEST, N_TRAIN  # noqa: E402
from kf.data import e2_function  # noqa: E402
from kf.flow import kernel_flow  # noqa: E402
from kf.kernels import KernelSpec, lengthscale_to_w, median_heuristic_lengthscale  # noqa: E402
from kf.predict import predict, relative_rmse  # noqa: E402
from kf.rho import rho, sample_batch  # noqa: E402

NEW_KEYS = ("diagnostics_config", "kf_from_mle", "kf_vr")
CHECKPOINTS = (0, 1000, 5000)


def load(ds):
    rng = np.random.default_rng(ds)
    X = rng.uniform(size=(N_TRAIN + N_TEST, D))
    f = e2_function(X)
    return X[:N_TRAIN], f[:N_TRAIN], X[N_TRAIN:], f[N_TRAIN:]


def run_job(job):
    ds, kind, a = job["data_seed"], job["kind"], job["args"]
    t0 = time.time()
    Xtr, ytr, Xte, fte = load(ds)
    spec = KernelSpec(d=D, lam=LAM)
    brng = np.random.default_rng(ds + 500)
    batches = [sample_batch(brng, N_TRAIN, N_F, N_C) for _ in range(a["rho_batches"])]

    def evaluate(theta):
        r = np.array([rho(Xtr, ytr, theta, spec, s, c) for s, c in batches])
        w = np.exp(theta)
        return {"w": w.tolist(), "rel_rmse": relative_rmse(predict(Xtr, ytr, Xte, w, LAM), fte),
                "mean_rho": float(r.mean()), "se_rho": float(r.std(ddof=1) / np.sqrt(r.size))}

    out = {"data_seed": ds, "kind": kind}
    if kind == "from_mle":
        th0 = np.log(np.array(job["w_mle"]))
        res = kernel_flow(Xtr, ytr, spec, th0, N_f=N_F, N_c=N_C, n_steps=a["steps_from_mle"], opt="adam",
                          seed=1000 + ds, run_dir=Path(a["runs"]) / f"seed{ds}_from_mle",
                          config={"data_seed": ds, "method": "kf_from_mle"})
        out["at_step"] = {str(t): evaluate(res["theta_hist"][t]) for t in CHECKPOINTS}
        out["final"] = evaluate(res["theta_final"])
        out["traj_w"] = np.exp(res["theta_hist"][::50]).tolist()
    else:
        mult = KF_INITS[kind]
        w_med = float(lengthscale_to_w(median_heuristic_lengthscale(Xtr)))
        res = kernel_flow(Xtr, ytr, spec, spec.pack(np.full(D, mult * w_med)), N_f=N_F, N_c=N_C,
                          n_steps=a["steps_vr"], opt="adam", lr=a["lr"], seed=1000 + ds,
                          run_dir=Path(a["runs"]) / f"seed{ds}_vr_{kind}",
                          config={"data_seed": ds, "method": f"kf_vr {kind}", "init_multiplier": mult},
                          batches_per_step=a["batches_per_step"], lr_schedule="cosine", lr_min=a["lr_min"])
        out["init_multiplier"] = mult
        out["final"] = evaluate(res["theta_final"])
        out["last_iterate"] = evaluate(res["theta_hist"][-1])
        out["traj_w"] = np.exp(res["theta_hist"][::30]).tolist()
    out["seconds"] = time.time() - t0
    print(f"seed {ds} {kind} done in {out['seconds']:.0f}s: rmse {out['final']['rel_rmse']:.4g} "
          f"rho {out['final']['mean_rho']:.4f}", flush=True)
    return out


def summ(entries):
    rm = np.array([e["rel_rmse"] for e in entries])
    rh = np.array([e["mean_rho"] for e in entries])
    W = np.array([e["w"] for e in entries])
    return {"rel_rmse": {"mean": float(rm.mean()), "sd": float(rm.std(ddof=1))},
            "mean_rho": {"mean": float(rh.mean()), "sd": float(rh.std(ddof=1))},
            "w": {"median": np.median(W, axis=0).tolist(), "mean": W.mean(axis=0).tolist(),
                  "min": W.min(axis=0).tolist(), "max": W.max(axis=0).tolist()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="must match the E2 base seed in results/e2.json")
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--steps-from-mle", type=int, default=5000)
    p.add_argument("--steps-vr", type=int, default=3000)
    p.add_argument("--batches-per-step", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr-min", type=float, default=1e-4)
    p.add_argument("--rho-batches", type=int, default=500)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs/e2_diag")
    p.add_argument("--replace", action="store_true", help="replace this script's own keys if present")
    a = vars(p.parse_args())

    path = Path(a["results"]) / "e2.json"
    e2 = json.loads(path.read_text())
    for k in ("seed", "n_seeds", "rho_batches"):
        if e2["config"][k] != a[k]:
            raise SystemExit(f"--{k.replace('_', '-')} = {a[k]} does not match e2.json ({e2['config'][k]})")
    if a["steps_from_mle"] < max(CHECKPOINTS):
        raise SystemExit("--steps-from-mle must be >= 5000 to report step 5000")
    clash = [k for k in NEW_KEYS if k in e2]
    if clash and not a["replace"]:
        raise SystemExit(f"e2.json already has {clash}; use --replace")
    by_seed = {r["data_seed"]: r for r in e2["per_seed"]}
    for ds in by_seed:
        Xtr, ytr, Xte, fte = load(ds)
        w = np.array(by_seed[ds]["methods"]["iso_median"]["w"])
        if abs(relative_rmse(predict(Xtr, ytr, Xte, w, LAM), fte) - by_seed[ds]["methods"]["iso_median"]["rel_rmse"]) > 1e-12:
            raise SystemExit(f"seed {ds}: regenerated data does not match e2.json")

    Path(a["runs"]).mkdir(parents=True, exist_ok=True)
    config = a | {"N_f": N_F, "N_c": N_C, "lam": LAM, "flow_seed": "1000 + data_seed",
                  "rho_batch_seed": "data_seed + 500 (same batches as e2_ard.py)",
                  "kf_from_mle": "init log w = log of e2.json ard_MLE w; (d) settings",
                  "kf_vr": "gradient mean over batches_per_step fresh batches; Adam, cosine lr lr -> lr_min"}
    (Path(a["runs"]) / "config.json").write_text(json.dumps(config, indent=2))

    seeds = sorted(by_seed)
    jobs = [{"data_seed": ds, "kind": "from_mle", "w_mle": by_seed[ds]["methods"]["ard_MLE"]["w"], "args": a}
            for ds in seeds]
    jobs += [{"data_seed": ds, "kind": k, "args": a} for k in KF_INITS for ds in seeds]
    jobs.sort(key=lambda j: j["kind"] == "from_mle")  # long VR jobs first
    with ProcessPoolExecutor(max_workers=a["workers"]) as ex:
        rows = list(ex.map(run_job, jobs))

    fm = sorted([r for r in rows if r["kind"] == "from_mle"], key=lambda r: r["data_seed"])
    for r in fm:
        m = by_seed[r["data_seed"]]["methods"]["ard_MLE"]
        s0 = r["at_step"]["0"]
        if abs(s0["rel_rmse"] - m["rel_rmse"]) > 1e-12 or abs(s0["mean_rho"] - m["mean_rho"]) > 1e-12:
            raise SystemExit(f"seed {r['data_seed']}: step-0 of kf_from_mle does not reproduce ard_MLE")
    kf_from_mle = {"per_seed": fm,
                   "summary": {**{f"step_{t}": summ([r["at_step"][str(t)] for r in fm]) for t in CHECKPOINTS},
                               "final": summ([r["final"] for r in fm])}}
    kf_vr = {}
    for k in KF_INITS:
        rs = sorted([r for r in rows if r["kind"] == k], key=lambda r: r["data_seed"])
        kf_vr[k] = {"per_seed": rs, "summary": {"final": summ([r["final"] for r in rs]),
                                                 "last_iterate": summ([r["last_iterate"] for r in rs])}}

    e2 = json.loads(path.read_text())
    e2.update({"diagnostics_config": config, "kf_from_mle": kf_from_mle, "kf_vr": kf_vr})
    path.write_text(json.dumps(e2, indent=2))

    def line(name, s):
        return (f"{name:24s} rmse {s['rel_rmse']['mean']:.4g} ± {s['rel_rmse']['sd']:.3g} | rho "
                f"{s['mean_rho']['mean']:.4f} ± {s['mean_rho']['sd']:.3g} | median w "
                + " ".join(f"{x:.3g}" for x in s["w"]["median"]))
    for t in CHECKPOINTS:
        print(line(f"from MLE, step {t}", kf_from_mle["summary"][f"step_{t}"]))
    print(line("from MLE, final", kf_from_mle["summary"]["final"]))
    for k in KF_INITS:
        print(line(f"VR {k}, final", kf_vr[k]["summary"]["final"]))
        print(line(f"VR {k}, last iterate", kf_vr[k]["summary"]["last_iterate"]))


if __name__ == "__main__":
    main()
