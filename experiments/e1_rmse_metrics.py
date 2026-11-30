"""E1 KF/MLE error ratios, computed from per-seed errors already in results/e1.json.

Adds key "rmse_metrics" to results/e1.json (existing keys untouched): for "KF from l*" and
"global KF", the per-seed ratio KF/MLE of
  rel_rmse  = RMSE(f_hat - y_test) / std(y_test)   (raw, noisy held-out targets) and
  rel_err_f = RMSE(f_hat - f_test) / std(f_test)   (noise-free held-out f),
with median, IQR and count > 1.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KEY = "rmse_metrics"
METRICS = ("rel_rmse", "rel_err_f")


def q(v):
    q25, q50, q75 = np.percentile(np.asarray(v, dtype=float), [25, 50, 75])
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

    mle = {r["data_seed"]: r for r in e1["per_seed"]}
    out = {"ratio_KF_over_MLE": {}}
    for m, blk in (("KF_init_l_star", "kf_init_l_star"), ("KF_global", "kf_global")):
        out["ratio_KF_over_MLE"][m] = {}
        for met in METRICS:
            per = {str(x["data_seed"]): x[met] / mle[x["data_seed"]][met]["MLE"] for x in e1[blk]["per_seed"]}
            v = list(per.values())
            out["ratio_KF_over_MLE"][m][met] = {"per_seed": per, **q(v),
                                                "n_greater_than_1": int(sum(r > 1 for r in v)), "n": len(v)}
    e1[KEY] = out
    path.write_text(json.dumps(e1, indent=2))
    for m, d in out["ratio_KF_over_MLE"].items():
        for met, b in d.items():
            print(f"{m:15s} {met:9s}: median {b['median']:.4f} IQR {b['q25']:.4f}-{b['q75']:.4f} "
                  f"(> 1 in {b['n_greater_than_1']}/{b['n']})")


if __name__ == "__main__":
    main()
