"""Checks on the E2 multi-start lowest-rho restarts. Must run after experiments/e2_multistart.py;
adds key "multistart_checks" to results/e2.json (existing keys untouched). Deterministic, no training.

1. Select-by-rho: median test RMSE, and the per-seed ratio RMSE / MLE RMSE (median, min, max).
2. Is x2 used? Per seed, test RMSE of the lowest-rho restart with w_2 set to --w2-off (others unchanged).
3. Per seed, lengthscale ratio l_d(KF lowest rho) / l_d(MLE), l = 1 / sqrt(2 w), d = 1, 2.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from e2_ard import LAM
from e2_diagnostics import load
from kf.predict import predict, relative_rmse

KEY = "multistart_checks"


def mm(v):
    v = np.asarray(v, dtype=float)
    return {"per_seed": v.tolist(), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="must match the E2 base seed in results/e2.json")
    p.add_argument("--w2-off", type=float, default=1e-12)
    p.add_argument("--results", default="results")
    p.add_argument("--replace", action="store_true", help=f"replace key {KEY!r} if present")
    a = p.parse_args()
    path = Path(a.results) / "e2.json"
    e2 = json.loads(path.read_text())
    if e2["config"]["seed"] != a.seed:
        raise SystemExit("--seed does not match e2.json")
    if KEY in e2 and not a.replace:
        raise SystemExit(f"e2.json already has {KEY!r}; use --replace")
    mle = {r["data_seed"]: r["methods"]["ard_MLE"] for r in e2["per_seed"]}

    seeds, rm, ratio, rm_on, rm_off, l_ratio = [], [], [], [], [], {1: [], 2: []}
    for s in e2["multistart"]["per_seed"]:
        ds, b = s["data_seed"], s["select_by_rho"]
        Xtr, ytr, Xte, fte = load(ds)
        w = np.array(b["w"])
        on = relative_rmse(predict(Xtr, ytr, Xte, w, LAM), fte)
        if abs(on - b["rel_rmse"]) > 1e-12 * b["rel_rmse"]:
            raise SystemExit(f"seed {ds}: recomputed RMSE {on} does not match stored {b['rel_rmse']}")
        w_off = w.copy()
        w_off[1] = a.w2_off
        off = relative_rmse(predict(Xtr, ytr, Xte, w_off, LAM), fte)
        wm = np.array(mle[ds]["w"])
        seeds.append(ds)
        rm.append(b["rel_rmse"])
        ratio.append(b["rel_rmse"] / mle[ds]["rel_rmse"])
        rm_on.append(on)
        rm_off.append(off)
        for d in (1, 2):  # l_KF / l_MLE = sqrt(w_MLE / w_KF)
            l_ratio[d].append(float(np.sqrt(wm[d - 1] / w[d - 1])))

    out = {"config": vars(a), "data_seeds": seeds,
           "select_by_rho_rel_rmse": mm(rm),
           "select_by_rho_ratio_to_mle": mm(ratio),
           "w2_off": {"rel_rmse_w2_on": rm_on, "rel_rmse_w2_off": rm_off,
                      "increase_factor": mm(np.array(rm_off) / np.array(rm_on)),
                      "w2_kf": [s["select_by_rho"]["w"][1] for s in e2["multistart"]["per_seed"]]},
           "lengthscale_ratio_kf_over_mle": {f"d{d}": mm(l_ratio[d]) | {"n_greater_than_1": int(sum(x > 1 for x in l_ratio[d]))}
                                             for d in (1, 2)}}
    out["lengthscale_ratio_kf_over_mle"]["all_greater_than_1_both_d"] = all(
        x > 1 for d in (1, 2) for x in l_ratio[d])
    e2 = json.loads(path.read_text())
    e2[KEY] = out
    path.write_text(json.dumps(e2, indent=2))

    print("seed | RMSE | ratio to MLE | RMSE w2 off | factor | l1 ratio | l2 ratio")
    for i, ds in enumerate(seeds):
        print(f"{ds} | {rm[i]:.3g} | {ratio[i]:.3g} | {rm_off[i]:.3g} | {rm_off[i] / rm_on[i]:.3g} | "
              f"{l_ratio[1][i]:.3g} | {l_ratio[2][i]:.3g}")
    for k in ("select_by_rho_rel_rmse", "select_by_rho_ratio_to_mle"):
        print(k, {x: out[k][x] for x in ("median", "min", "max")})
    print("w2-off increase factor", {x: out["w2_off"]["increase_factor"][x] for x in ("median", "min", "max")})
    for d in ("d1", "d2"):
        r = out["lengthscale_ratio_kf_over_mle"][d]
        print(f"l ratio {d}", {x: r[x] for x in ("median", "min", "max", "n_greater_than_1")})
    print("all > 1 both d:", out["lengthscale_ratio_kf_over_mle"]["all_greater_than_1_both_d"])


if __name__ == "__main__":
    main()
