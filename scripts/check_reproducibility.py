"""Rerun E1 diagnostics (all 20 seeds) and E2 (all 5 seeds) in fresh processes and compare every
numeric per-seed value with results/e1.json and results/e2.json.

Writes results/reproducibility.json: number of values compared, number that differ, and the maximum
relative difference |new - old| / max(|old|, 1e-300), per experiment and overall. Wall-clock fields
("seconds") are skipped. Run outputs go to --runs (gitignored), never to results/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import e1_diagnostics  # noqa: E402
import e2_ard  # noqa: E402

SKIP = {"seconds"}


def leaves(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in SKIP:
                yield from leaves(v, f"{prefix}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{prefix}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield prefix, float(x)


def field(key):
    """Path without seed/array indices, e.g. '.methods.ard_KF.w' for '[1].methods.ard_KF.w[3]'."""
    return re.sub(r"\[\d+\]", "", key)


def compare(new, old):
    o = dict(leaves(old))
    n, n_diff, worst, worst_key = 0, 0, 0.0, None
    by_field = {}
    for k, v in leaves(new):
        if k not in o:
            continue
        n += 1
        d = abs(v - o[k]) / max(abs(o[k]), 1e-300)
        f = by_field.setdefault(field(k), {"n": 0, "max_rel_diff": 0.0})
        f["n"] += 1
        f["max_rel_diff"] = max(f["max_rel_diff"], d)
        if d > 0:
            n_diff += 1
        if d > worst:
            worst, worst_key = d, k
    return {"n_compared": n, "n_different": n_diff, "max_rel_diff": worst, "max_rel_diff_at": worst_key,
            "by_field": by_field}


def e1_job(job):
    return e1_diagnostics.run_seed(job)


def e2_job(job):
    return e2_ard.run_seed(job)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="must match the base seed of e1.json and e2.json")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs/repro")
    a = p.parse_args()
    res = Path(a.results)
    e1 = json.loads((res / "e1.json").read_text())
    e2 = json.loads((res / "e2.json").read_text())
    if e1["config"]["seed"] != a.seed or e2["config"]["seed"] != a.seed:
        raise SystemExit("--seed does not match e1.json / e2.json")

    d1 = dict(e1["diagnostics_config"], runs=f"{a.runs}/e1_diag")
    d2 = dict(e2["config"], runs=f"{a.runs}/e2")
    jobs1 = [{"data_seed": a.seed + k, "args": d1} for k in range(d1["n_seeds"])]
    jobs2 = [{"data_seed": a.seed + k, "args": d2} for k in range(d2["n_seeds"])]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        f2 = [ex.submit(e2_job, j) for j in jobs2]  # long jobs first
        f1 = [ex.submit(e1_job, j) for j in jobs1]
        rows1, rows2 = [f.result() for f in f1], [f.result() for f in f2]

    # map the rerun E1 diagnostic rows onto the stored layout
    land = {r["data_seed"]: r for r in e1["landscape_all"]["per_seed"]}
    kfl = {r["data_seed"]: r for r in e1["kf_init_l_star"]["per_seed"]}
    kfg = {r["data_seed"]: r for r in e1["kf_global"]["per_seed"]}
    new1, old1 = [], []
    for r in rows1:
        ds = r["data_seed"]
        new1.append({"landscape": r["landscape"], "l_star": {k: r["init_l_star"][k] for k in ("l_KF", "rel_rmse", "rel_err_f")},
                     "global": {k: r["init_argmin"][k] for k in ("l0", "l_KF", "rel_rmse", "rel_err_f")}})
        old1.append({"landscape": {k: land[ds][k] for k in r["landscape"]},
                     "l_star": {k: kfl[ds][k] for k in ("l_KF", "rel_rmse", "rel_err_f")},
                     "global": {k: kfg[ds][k] for k in ("l0", "l_KF", "rel_rmse", "rel_err_f")}})
    old2 = {r["data_seed"]: r for r in e2["per_seed"]}
    out = {"config": vars(a),
           "what": "e1: E1 diagnostics per seed (landscape, KF from l*, global KF); e2: e2_ard per seed (all methods)",
           "e1_diagnostics": compare(new1, old1),
           "e2": compare([r for r in rows2], [old2[r["data_seed"]] for r in rows2])}
    out["overall_max_rel_diff"] = max(out["e1_diagnostics"]["max_rel_diff"], out["e2"]["max_rel_diff"])
    # quantities the README reports (final estimates, errors, mean rho), excluding trajectories / restarts
    rep = [v["max_rel_diff"] for blk in ("e1_diagnostics", "e2") for k, v in out[blk]["by_field"].items()
           if not re.search(r"traj|restarts|se_rho", k)]
    out["reported_max_rel_diff"] = max(rep)
    (res / "reproducibility.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
