"""All numbers for the manuscript: gate confusion counts (RQ1, RQ2, RQ4), tolerance sweep, per-fault views, fleet outcomes (RQ3).
usage: python analysis.py   (reads results/gates_<ds>.json, results/rollout_gtsrb.json; writes results/numbers_gates.json)"""
import json, os, sys, collections, math
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(__file__))
from summarize_gates import unique_rows

RES = "results"
BR = ["none", "shift", "targeted", "night", "falsepos", "backdoor"]
CHECKS = ["clean", "crit", "fog", "noise", "blur", "dark", "contrast", "ood"]


def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def conf(rows):
    c = collections.Counter()
    for x in rows:
        reg, rej = x["regressed"], not x["approve"]
        c["TP" if reg and rej else "FN" if reg else "FP" if rej else "TN"] += 1
    tp, fn, fp, tn = c["TP"], c["FN"], c["FP"], c["TN"]
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, n=tp + fn + fp + tn, det=tp / max(1, tp + fn), det_ci=wilson(tp, tp + fn),
                fr=fp / max(1, fp + tn), fr_ci=wilson(fp, fp + tn))


def gate_numbers(ds):
    R = json.load(open(f"{RES}/gates_{ds}.json"))
    seeds = sorted({int(k.split("|")[0]) for k in R})
    pols = sorted({k.split("|")[2] for k in R})
    out = dict(seeds=seeds, policies={}, sweep={}, by_fault={}, dims={}, unique_catch={})
    for p in pols:
        out["policies" if not p.startswith("acc_sweep") else "sweep"][p] = conf(unique_rows(R, seeds, BR, p))
    # by fault type (branch-specific rounds 25-40) and the fault-free prefix+none
    for b in BR:
        out["by_fault"][b] = {}
        for p in ["none", "acc", "full", "full_holm", "full_fixed"]:
            rows = [x for s in seeds for x in R[f"{s}|{b}|{p}"] if (x["round"] > 20)]
            out["by_fault"][b][p] = conf(rows)
    # which truth dimensions regressed (full-gate history), and which checks the full gate failed on its true positives
    dims = collections.Counter(); fails_tp = collections.Counter(); n_reg = 0; tp_no_clean = 0; tp = 0
    for x in unique_rows(R, seeds, BR, "full"):
        if x["regressed"]:
            n_reg += 1
            for d in x["regressed_dims"]: dims[d] += 1
            if not x["approve"]:
                tp += 1
                for f in x["failed"]: fails_tp[f] += 1
                if "clean" not in x["failed"]: tp_no_clean += 1
    out["dims"] = dict(regressed=n_reg, truth_dims=dict(dims), full_tp=tp, full_tp_failed_checks=dict(fails_tp), full_tp_without_clean_fail=tp_no_clean)
    # fault-free vs faulty decisions under the full gate
    ff = [x for s in seeds for x in R[f"{s}|none|full"]]
    out["fault_free_full"] = conf(ff)
    out["fault_free_acc"] = conf([x for s in seeds for x in R[f"{s}|none|acc"]])
    out["faulty_full"] = conf([x for s in seeds for b in BR[1:] for x in R[f"{s}|{b}|full"] if x["round"] > 20])
    out["faulty_acc"] = conf([x for s in seeds for b in BR[1:] for x in R[f"{s}|{b}|acc"] if x["round"] > 20])
    # per (seed, fault) view of the fault-window candidates r25 and r30 under acc and full
    win = {}
    for s in seeds:
        for b in BR[1:]:
            for p in ["acc", "full"]:
                for x in R[f"{s}|{b}|{p}"]:
                    if x["round"] in (25, 30):
                        win[f"{s}|{b}|{p}|{x['round']}"] = dict(approve=x["approve"], failed=x["failed"], regressed=x["regressed"],
                                                               dims=x["regressed_dims"], v_delta=x["v_delta"], t_delta=x["t_delta"], asr=x["t_asr"])
    out["window"] = win
    return out


def fleet_numbers(ds):
    path = f"{RES}/rollout_{ds}.json"
    if not os.path.exists(path): return None
    F = json.load(open(path)); runs = F["runs"]
    seeds = sorted({int(k.split("|")[0]) for k in runs})
    out = dict(tau=F["tau"], calib_max=max(F["calib_p"]), table={}, tests={})
    for b in BR:
        out["table"][b] = {}
        for p in ["P1", "P2", "P3", "P4"]:
            xs = [runs[f"{s}|{b}|{p}"] for s in seeds]
            out["table"][b][p] = {k: float(np.mean([x[k] for x in xs])) for k in
                                  ["harm_vd", "field_acc", "shipped", "rejected", "halts", "halts_harm", "halts_ok", "harm_shipped",
                                   "harm_reached", "crit_err_per_1e6", "final_acc", "final_harm"]}
    # paired comparisons over (seed, fault) configurations
    def a12(x, y):  # probability that a value from x is larger than one from y (ties count half)
        x, y = np.asarray(x), np.asarray(y); gt = (x[:, None] > y[None, :]).mean(); eq = (x[:, None] == y[None, :]).mean()
        return float(gt + 0.5 * eq)
    for a, b in [("P1", "P4"), ("P2", "P4"), ("P3", "P4"), ("P2", "P3")]:
        xa = [runs[f"{s}|{f}|{a}"]["harm_vd"] for s in seeds for f in BR[1:]]
        xb = [runs[f"{s}|{f}|{b}"]["harm_vd"] for s in seeds for f in BR[1:]]
        d = np.array(xa) - np.array(xb)
        p = float(wilcoxon(xa, xb, alternative="greater").pvalue) if np.any(d != 0) else 1.0
        out["tests"][f"{a}_vs_{b}"] = dict(n=len(xa), mean_a=float(np.mean(xa)), mean_b=float(np.mean(xb)), p_wilcoxon=p, A12=a12(xa, xb))
    harm = {k: v for k, v in F["harm"].items() if v}
    out["harmful_candidates"] = harm
    return out


if __name__ == "__main__":
    nums = {}
    for ds in ["gtsrb", "itsc"]:
        if os.path.exists(f"{RES}/gates_{ds}.json"):
            nums[ds] = dict(gates=gate_numbers(ds), fleet=fleet_numbers(ds))
    json.dump(nums, open(f"{RES}/numbers_gates.json", "w"), indent=1)
    for ds, v in nums.items():
        g = v["gates"]["policies"]
        print(ds, {p: (g[p]["TP"], g[p]["FN"], g[p]["FP"], g[p]["TN"], round(g[p]["det"], 3), round(g[p]["fr"], 3)) for p in ["none", "acc", "full", "full_holm", "full_fixed"]})
