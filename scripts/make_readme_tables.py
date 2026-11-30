"""Generate README.md from scripts/README.template.md and results/*.json.

Every number in README.md comes from here: experiment settings from the json configs, results from the
json results, and a few derived quantities (KF/MLE ratios for the E1 inits, per-seed E2 RMSE ratios,
MLE weights at the box bound, VR last-iterate vs final) computed below from per-seed values.
Placeholders are <<name>>; the script fails if one is missing or unused.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kf.mle import LOG_BOUND  # noqa: E402


def fmt(x, sig=3):
    """Significant-figure formatting with compact exponents (8.8e-5, not 8.80e-05)."""
    x = float(x)
    if x == 0:
        return "0"
    if abs(x) >= 10 ** sig:  # 940 / 1,900 rather than 9.4e2 / 1.9e3
        return f"{round(x, sig - 1 - int(np.floor(np.log10(abs(x))))):,.0f}"
    s = f"{x:.{sig - 1}e}" if abs(x) < 1e-3 else f"{x:.{sig}g}"
    if "e" in s:
        m, e = s.split("e")
        if "." in m:
            m = m.rstrip("0").rstrip(".")
        s = f"{m}e{e}"
        m, e = s.split("e")
        s = f"{m}e{int(e)}"
    return s


def pm(d, sig=3):
    return f"{fmt(d['mean'], sig)} ± {fmt(d['sd'], 2)}"


def quart(v):
    q25, q50, q75 = np.percentile(np.asarray(v, dtype=float), [25, 50, 75])
    return {"median": float(q50), "q25": float(q25), "q75": float(q75)}


def ratio_cell(r, n_gt, n):
    return f"{fmt(r['median'])} [{fmt(r['q25'])}–{fmt(r['q75'])}], {n_gt}/{n}"


def e1_values(e1):
    c, s, dc = e1["config"], e1["summary"], e1["diagnostics_config"]
    ps = e1["per_seed"]
    n = len(ps)
    hi, lo = max(c["inits"]), min(c["inits"])
    rm = e1["rmse_metrics"]["ratio_KF_over_MLE"]

    def init_ratio(l0):
        v = [r["rel_err_f"][f"KF_l0_{l0}"] / r["rel_err_f"]["MLE"] for r in ps]
        return quart(v), int(sum(x > 1 for x in v))

    # stored ratios must agree with a recomputation from per-seed values
    mle_err = {r["data_seed"]: r["rel_err_f"]["MLE"] for r in ps}
    for key, blk in (("KF_init_l_star", "kf_init_l_star"), ("KF_global", "kf_global")):
        v = [x["rel_err_f"] / mle_err[x["data_seed"]] for x in e1[blk]["per_seed"]]
        assert abs(np.median(v) - rm[key]["rel_err_f"]["median"]) < 1e-12

    def side(sc):
        return f"{sc['above']} / {sc['below']}"

    def ratio_from_store(key):
        r = rm[key]["rel_err_f"]
        return ratio_cell(r, r["n_greater_than_1"], r["n"])

    rows = [
        ("true l* (reference)", fmt(c["l_star"]), "–", pm(s["rel_err_f"]["l_star"]), pm(s["rel_rmse"]["l_star"]), "–"),
        ("MLE", pm(s["lengthscale"]["MLE"]), "–", pm(s["rel_err_f"]["MLE"]), pm(s["rel_rmse"]["MLE"]), "–"),
        (f"KF from l* = {fmt(c['l_star'])}", pm(e1["kf_init_l_star"]["l_KF"]), side(e1["kf_init_l_star"]["side_counts"]),
         pm(e1["kf_init_l_star"]["rel_err_f"]), pm(e1["kf_init_l_star"]["rel_rmse"]), ratio_from_store("KF_init_l_star")),
    ]
    for l0 in (hi, lo):
        q, ngt = init_ratio(l0)
        k = f"KF_l0_{l0}"
        rows.append((f"KF from l0 = {fmt(l0)}", pm(s["lengthscale"][k]), side(s["side_counts"][k]),
                     pm(s["rel_err_f"][k]), pm(s["rel_rmse"][k]), ratio_cell(q, ngt, n)))
    g = e1["kf_global"]
    rows.append(("global KF (from landscape argmin)", pm(g["l_KF"]), side(g["side_counts"]), pm(g["rel_err_f"]),
                 pm(g["rel_rmse"]), ratio_from_store("KF_global")))
    head = ("| method | l | above / below l* | noise-free test error | raw test RMSE | ratio to MLE (noise-free) |\n"
            "|---|---|---|---|---|---|\n")
    table = head + "\n".join("| " + " | ".join(r) + " |" for r in rows)

    la = e1["landscape_all"]
    l_mle = {r["data_seed"]: r["l_MLE"] for r in ps}
    arg_mle = [x["argmin_l"] / l_mle[x["data_seed"]] for x in la["per_seed"]]
    r_l = rm["KF_init_l_star"]["rel_err_f"]
    r_g = rm["KF_global"]["rel_err_f"]
    return {
        "E1_TABLE": table,
        "e1_Ntot": c["N_total"], "e1_lstar": fmt(c["l_star"]), "e1_noise": fmt(c["noise_var"]),
        "e1_Ntr": c["N_train"], "e1_Nte": c["N_test"], "e1_lam": fmt(c["lam"]), "e1_Nf": c["N_f"],
        "e1_Nc": c["N_c"], "e1_steps": c["steps"], "e1_restarts": c["mle_restarts"], "e1_nseeds": n,
        "e1_gridn": dc["grid_n"], "e1_gridmin": fmt(dc["grid_min"]), "e1_gridmax": fmt(dc["grid_max"]),
        "e1_landb": dc["landscape_batches"],
        "e1_argmin_med": fmt(la["argmin_over_l_star"]["median"]), "e1_argmin_q25": fmt(la["argmin_over_l_star"]["q25"]),
        "e1_argmin_q75": fmt(la["argmin_over_l_star"]["q75"]), "e1_argmin_above": la["n_argmin_above_l_star"],
        "e1_meancurve_min": fmt(la["mean_curve_min"]), "e1_meancurve_arg": fmt(la["mean_curve_argmin_l"]),
        "e1_mle_l": pm(s["lengthscale"]["MLE"]), "e1_mle_err": fmt(s["rel_err_f"]["MLE"]["mean"]),
        "e1_lstar_err": fmt(s["rel_err_f"]["l_star"]["mean"]),
        "e1_init_hi": fmt(hi), "e1_hi_above": s["side_counts"][f"KF_l0_{hi}"]["above"],
        "e1_init_lo": fmt(lo), "e1_lo_below": s["side_counts"][f"KF_l0_{lo}"]["below"],
        "e1_lstarkf_l": pm(e1["kf_init_l_star"]["l_KF"]),
        "e1_lstarkf_ratio": f"{fmt(r_l['median'])}, worse in {r_l['n_greater_than_1']}/{r_l['n']}",
        "e1_glob_ratio": f"{fmt(r_g['median'])}, worse in {r_g['n_greater_than_1']}/{r_g['n']}",
        "e1_seed": c["seed"],
        "e1_arg_gt_mle": int(sum(x > 1 for x in arg_mle)), "e1_arg_mle_med": fmt(np.median(arg_mle)),
        "e1_arg_mle_lo": fmt(min(arg_mle), 2), "e1_arg_mle_hi": fmt(max(arg_mle), 2),
    }


def e2_values(e2):
    c, s, dc = e2["config"], e2["summary"], e2["diagnostics_config"]
    fm, vr = e2["kf_from_mle"], e2["kf_vr"]
    mult = c["kf_init_multipliers"]
    std = list(mult)  # ard_KF, ard_KF_x10, ard_KF_x0.1

    def wcell(sm):
        return ", ".join(fmt(x) for x in sm["w"]["median"])

    def row(name, sm):
        return (name, pm(sm["rel_rmse"]), pm(sm["mean_rho"]), wcell(sm))

    def init_name(k):
        return "median" if mult[k] == 1 else f"{fmt(mult[k])}× median"

    rows = [row("(a) isotropic, median heuristic", s["iso_median"]),
            row("(b) isotropic KF", s["iso_KF"]),
            row("(c) ARD MLE", s["ard_MLE"])]
    for t in ("1000", "5000"):
        rows.append(row(f"ARD KF from MLE, step {t}", fm["summary"][f"step_{t}"]))
    rows.append(row("ARD KF from MLE, final estimate", fm["summary"]["final"]))
    rows.append(row("(d) ARD KF, init median", s["ard_KF"]))
    for k in std[1:]:
        rows.append(row(f"ARD KF, init {init_name(k)}", s[k]))
    for k in std:
        rows.append(row(f"ARD KF, VR, init {init_name(k)}", vr[k]["summary"]["final"]))
    ms = e2["multistart"]
    mc = e2["multistart_checks"]
    lr = mc["lengthscale_ratio_kf_over_mle"]
    assert lr["all_greater_than_1_both_d"]  # condition for the E1+E2 lengthscale finding
    sel = ms["summary"]["select_by_rho"]
    rr = mc["select_by_rho_ratio_to_mle"]
    rows.append((f"multi-start KF (select by ρ, {ms['config']['n_restarts']} restarts)",
                 f"median {fmt(mc['select_by_rho_rel_rmse']['median'])}; {fmt(rr['median'], 2)}× MLE "
                 f"(range {fmt(rr['min'], 2)}–{fmt(rr['max'], 2)}×)", pm(sel["mean_rho"]), wcell(sel)))
    head = "| method | test RMSE | mean ρ | median w₁, …, w₅ |\n|---|---|---|---|\n"
    table = head + "\n".join("| " + " | ".join(r) + " |" for r in rows)

    # step 0 of KF-from-MLE must be the MLE row
    assert fm["summary"]["step_0"]["rel_rmse"]["mean"] == s["ard_MLE"]["rel_rmse"]["mean"]

    mle_rmse = {r["data_seed"]: r["methods"]["ard_MLE"]["rel_rmse"] for r in e2["per_seed"]}
    ratios = [r["methods"][k]["rel_rmse"] / mle_rmse[r["data_seed"]] for r in e2["per_seed"] for k in std]
    std_rho = [s[k]["mean_rho"]["mean"] for k in std]
    vr_rho = [vr[k]["summary"]["final"]["mean_rho"]["mean"] for k in std]
    vr_rmse = [vr[k]["summary"]["final"]["rel_rmse"]["mean"] for k in std]
    lastdiff = max(abs(r["last_iterate"]["rel_rmse"] - r["final"]["rel_rmse"]) / r["final"]["rel_rmse"]
                   for k in std for r in vr[k]["per_seed"])
    irr = np.array([r["methods"]["ard_MLE"]["w"][2:] for r in e2["per_seed"]])
    at_bound = int(np.sum(np.abs(np.log(irr) + LOG_BOUND) < 1e-6))
    wf = fm["summary"]["final"]["w"]["median"]
    return {
        "E2_TABLE": table,
        "e2_d": c["d"], "e2_Ntr": c["N_train"], "e2_Nte": c["N_test"], "e2_nseeds": c["n_seeds"],
        "e2_lam": fmt(c["lam"]), "e2_Nf": c["N_f"], "e2_Nc": c["N_c"], "e2_steps": c["steps"],
        "e2_m_hi": fmt(max(mult.values())), "e2_m_lo": fmt(min(mult.values())),
        "e2_vr_bps": dc["batches_per_step"], "e2_vr_lr": fmt(dc["lr"]), "e2_vr_lrmin": fmt(dc["lr_min"]),
        "e2_vr_steps": dc["steps_vr"], "e2_rhob": c["rho_batches"],
        "e2_fm_rho": fmt(fm["summary"]["final"]["mean_rho"]["mean"]),
        "e2_fm_rmse": fmt(fm["summary"]["final"]["rel_rmse"]["mean"]),
        "e2_mle_rmse": fmt(s["ard_MLE"]["rel_rmse"]["mean"]),
        "e2_fm_wirr_max": fmt(max(wf[2:])),
        "e2_std_rho_lo": fmt(min(std_rho)), "e2_std_rho_hi": fmt(max(std_rho)),
        "e2_std_ratio_lo": fmt(min(ratios), 2), "e2_std_ratio_hi": fmt(max(ratios), 2),
        "e2_vr_rho_lo": fmt(min(vr_rho)), "e2_vr_rho_hi": fmt(max(vr_rho)),
        "e2_vr_rmse_lo": fmt(min(vr_rmse)), "e2_vr_rmse_hi": fmt(max(vr_rmse)),
        "e2_vr_lastdiff": fmt(lastdiff, 2),
        "e2_mle_at_bound": at_bound, "e2_mle_irr_n": irr.size, "log_bound": fmt(LOG_BOUND),
        "e2_seed": c["seed"],
        "e2_ms_n": ms["config"]["n_restarts"], "e2_ms_lo": fmt(ms["config"]["lo"]),
        "e2_ms_hi": fmt(ms["config"]["hi"]),
        "e2_mle_rho": fmt(s["ard_MLE"]["mean_rho"]["mean"]),
        "e2_ms_rho_min": fmt(min(r["mean_rho"] for sd in ms["per_seed"] for r in sd["restarts"])),
        "e2_ms_nbelow": ms["summary"]["n_rho_below_threshold_total"], "e2_ms_ntot": ms["summary"]["n_restarts_total"],
        "e2_ms_thr": fmt(ms["config"]["rho_threshold"]),
        "e2_ms_sel_rho": pm(ms["summary"]["select_by_rho"]["mean_rho"]),
        "e2_ms_sel_rmse_med": fmt(mc["select_by_rho_rel_rmse"]["median"]),
        "e2_ms_ratio_med": fmt(rr["median"], 2),
        "e2_ms_ratio_lo": fmt(rr["min"], 2), "e2_ms_ratio_hi": fmt(rr["max"], 2),
        "e2_ms_w2off": fmt(mc["config"]["w2_off"]),
        "e2_ms_off_lo": fmt(mc["w2_off"]["increase_factor"]["min"], 2),
        "e2_ms_off_hi": fmt(mc["w2_off"]["increase_factor"]["max"], 2),
        "e2_ms_off_med": fmt(mc["w2_off"]["increase_factor"]["median"], 2),
        "e2_ms_l2_med": fmt(lr["d2"]["median"], 2), "e2_ms_l2_lo": fmt(lr["d2"]["min"], 2),
        "e2_ms_l2_hi": fmt(lr["d2"]["max"], 2), "e2_l2_n": lr["d2"]["n_greater_than_1"],
        "e2_l1_med": fmt(lr["d1"]["median"], 2), "e2_l1_lo": fmt(lr["d1"]["min"], 2),
        "e2_l1_hi": fmt(lr["d1"]["max"], 2), "e2_l1_n": lr["d1"]["n_greater_than_1"],
        "e2_ms_sp_lo": f"{ms['summary']['spearman_r_min']:.2f}", "e2_ms_sp_hi": f"{ms['summary']['spearman_r_max']:.2f}",
        "e2_ms_sp_med": f"{ms['summary']['spearman_r_median']:.2f}",
        "e2_ms_sel_oracle": ms["summary"]["n_select_is_oracle"],
        "e2_ms_oracle_rmse": pm(ms["summary"]["oracle_rmse"]["rel_rmse"]),
    }


def t7_values(t7):
    c = t7["config"]
    return {"t7_l": fmt(c["l_star"]), "t7_lam": fmt(c["lam"]), "t7_Nf": c["N_f"], "t7_Nc": c["N_c"],
            "t7_n": f"{c['n_batches']:,}", "t7_seed": c["seed"], "t7_a": fmt(t7["beta_a"]),
            "t7_b": fmt(t7["beta_b"]), "t7_bmean": fmt(t7["beta_mean"]), "t7_bsd": fmt(t7["beta_sd"], 4),
            "t7_mean": fmt(t7["mean"], 5), "t7_se": fmt(t7["se"], 2), "t7_z": f"{t7['z']:+.2f}",
            "t7_sd": fmt(t7["sd"], 4), "t7_D": fmt(t7["ks_D"], 3), "t7_p": fmt(t7["ks_p"], 3)}


def repro_values(rp):
    def rep(blk):  # quantities the README reports: not trajectories, restarts or standard errors
        return max(v["max_rel_diff"] for k, v in rp[blk]["by_field"].items()
                   if not re.search(r"traj|restarts|se_rho", k))
    e2_worst = max(((k, v["max_rel_diff"]) for k, v in rp["e2"]["by_field"].items()
                    if not re.search(r"traj|restarts|se_rho", k)), key=lambda kv: kv[1])[0]
    e2_other = max(v["max_rel_diff"] for k, v in rp["e2"]["by_field"].items()
                   if not re.search(r"traj|restarts|se_rho", k) and e2_worst.split(".")[2] not in k)
    assert e2_worst.startswith(".methods.ard_KF_x0.1.")
    n = rp["e1_diagnostics"]["n_compared"] + rp["e2"]["n_compared"]
    nd = rp["e1_diagnostics"]["n_different"] + rp["e2"]["n_different"]
    return {"repro_e1": fmt(rep("e1_diagnostics"), 1), "repro_e2": fmt(rep("e2"), 1),
            "repro_e2_other": fmt(e2_other, 1), "repro_n": f"{n:,}", "repro_ndiff": f"{nd:,}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="unused (no randomness); accepted for uniformity")
    p.add_argument("--results", default="results")
    p.add_argument("--template", default="scripts/README.template.md")
    p.add_argument("--out", default="README.md")
    a = p.parse_args()
    r = Path(a.results)
    load = lambda name: json.loads((r / name).read_text())  # noqa: E731
    v = {**t7_values(load("test7.json")), **e1_values(load("e1.json")), **e2_values(load("e2.json")),
         **repro_values(load("reproducibility.json"))}

    tpl = Path(a.template).read_text()
    used = set(re.findall(r"<<(\w+)>>", tpl))
    missing, unused = used - v.keys(), v.keys() - used
    if missing or unused:
        raise SystemExit(f"placeholders missing values: {sorted(missing)}; values not used: {sorted(unused)}")
    out = re.sub(r"<<(\w+)>>", lambda m: str(v[m.group(1)]), tpl)
    Path(a.out).write_text(out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
