"""E1 RMSE comparisons, computed from per-seed held-out RMSEs already in results/e1.json.

Adds key "rmse_metrics" to results/e1.json (existing keys untouched):
- per-seed ratio rel_rmse(KF) / rel_rmse(MLE) for "KF from l*" and "global KF": median, IQR, count > 1;
- excess error sqrt(rel_rmse^2 - noise_var / var(y_test)) for every method, i.e. the held-out error
  with the irreducible noise removed (relative to std(y_test)). If rel_rmse^2 < noise_var/var(y_test)
  the excess is undefined: recorded as null and counted, never clamped.
var(y_test) is recomputed by regenerating each seed's data (checked against E1's RMSE at l*).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from e1_lengthscale import L_STAR, LAM, N_TOTAL, N_TRAIN, NOISE, S2
from kf.data import sample_gp_1d
from kf.kernels import lengthscale_to_w
from kf.predict import predict, relative_rmse

KEY = "rmse_metrics"


def q(v):
    v = np.asarray(v, dtype=float)
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return {"median": float(q50), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="must match the E1 base seed in results/e1.json")
    p.add_argument("--results", default="results")
    p.add_argument("--replace", action="store_true", help=f"replace key {KEY!r} if present")
    a = p.parse_args()
    path = Path(a.results) / "e1.json"
    e1 = json.loads(path.read_text())
    if e1["config"]["seed"] != a.seed:
        raise SystemExit("--seed does not match e1.json")
    if KEY in e1 and not a.replace:
        raise SystemExit(f"e1.json already has {KEY!r}; use --replace")

    rmse = {}  # method -> {data_seed: rel_rmse}
    for r in e1["per_seed"]:
        for m, v in r["rel_rmse"].items():
            rmse.setdefault(m, {})[r["data_seed"]] = v
    for m, blk in (("KF_init_l_star", "kf_init_l_star"), ("KF_global", "kf_global")):
        rmse[m] = {x["data_seed"]: x["rel_rmse"] for x in e1[blk]["per_seed"]}
    seeds = [r["data_seed"] for r in e1["per_seed"]]

    noise_frac = {}
    for ds in seeds:
        X, y = sample_gp_1d(np.random.default_rng(ds), N_TOTAL, L_STAR, S2, NOISE)
        Xtr, ytr, Xte, yte = X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:]
        check = relative_rmse(predict(Xtr, ytr, Xte, lengthscale_to_w(L_STAR), LAM), yte)
        if abs(check - rmse["l_star"][ds]) > 1e-12:
            raise SystemExit(f"seed {ds}: regenerated data does not match E1")
        noise_frac[ds] = NOISE / float(np.var(yte))

    out = {"noise_var": NOISE, "noise_var_over_var_y_test": {str(s): noise_frac[s] for s in seeds},
           "ratio_KF_over_MLE": {}, "excess_error": {}}
    for m in ("KF_init_l_star", "KF_global"):
        ratios = [rmse[m][s] / rmse["MLE"][s] for s in seeds]
        out["ratio_KF_over_MLE"][m] = {"per_seed": {str(s): r for s, r in zip(seeds, ratios)}, **q(ratios),
                                       "n_greater_than_1": int(sum(r > 1 for r in ratios)), "n": len(ratios)}
    for m in rmse:
        per, vals = {}, []
        for s in seeds:
            d = rmse[m][s] ** 2 - noise_frac[s]
            per[str(s)] = float(np.sqrt(d)) if d >= 0 else None
            if d >= 0:
                vals.append(np.sqrt(d))
        blk = {"per_seed": per, "n_undefined": sum(v is None for v in per.values()), "n": len(seeds)}
        if vals:
            blk |= {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    **q(vals)}
        out["excess_error"][m] = blk

    e1 = json.loads(path.read_text())
    e1[KEY] = out
    path.write_text(json.dumps(e1, indent=2))
    for m, b in out["ratio_KF_over_MLE"].items():
        print(f"ratio {m}: median {b['median']:.4f} IQR {b['q25']:.4f}-{b['q75']:.4f} (> 1 in {b['n_greater_than_1']}/{b['n']})")
    for m, b in out["excess_error"].items():
        extra = f"mean {b['mean']:.4g} sd {b['sd']:.4g} median {b['median']:.4g}" if "mean" in b else ""
        print(f"excess {m:16s}: {extra}  undefined {b['n_undefined']}/{b['n']}")


if __name__ == "__main__":
    main()
