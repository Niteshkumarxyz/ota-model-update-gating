"""Summaries of gates.py output: confusion counts per policy (over all candidate decisions), per fault type, and the
fault-window view (candidates of rounds 25 and 30, which were trained with faulty updates)."""
import json, sys, collections
import numpy as np

POL = ["none", "acc", "full", "full_holm", "full_fixed", "acc_fixed", "no_crit", "no_scen", "no_ood", "crit_only", "scen_only", "ood_only"]


def confusion(rows):
    c = collections.Counter()
    for x in rows:
        reg, rej = x["regressed"], not x["approve"]
        c["TP" if reg and rej else "FN" if reg else "FP" if rej else "TN"] += 1
    return c


def unique_rows(R, seeds, branches, pol):
    """Each decision once: rounds 5-20 are shared by all branches of a seed, so they are taken from the fault-free run."""
    rows = []
    for s in seeds:
        for b in branches:
            rows += [x for x in R.get(f"{s}|{b}|{pol}", []) if b == "none" or x["round"] > 20]
    return rows


def summarize(path, label=None):
    R = json.load(open(path))
    keys = [k.split("|") for k in R]
    seeds = sorted({int(k[0]) for k in keys}); branches = []
    for k in keys:
        if k[1] not in branches: branches.append(k[1])
    out = {}
    for pol in POL:
        allr = unique_rows(R, seeds, branches, pol)
        c = confusion(allr)
        tp, fn, fp, tn = c["TP"], c["FN"], c["FP"], c["TN"]
        out[pol] = dict(TP=tp, FN=fn, FP=fp, TN=tn, recall=tp / max(1, tp + fn), false_rej=fp / max(1, fp + tn), n=len(allr))
    return out, R, seeds, branches


if __name__ == "__main__":
    out, R, seeds, branches = summarize(sys.argv[1])
    for pol, v in out.items():
        print(f"{pol:11s} n={v['n']:3d} TP={v['TP']:3d} FN={v['FN']:3d} FP={v['FP']:3d} TN={v['TN']:3d} "
              f"detect={v['recall']:.2f} falsereject={v['false_rej']:.2f}")
    print("\nfault-window candidates (r25, r30): regressed dims and decisions per policy")
    for s in seeds:
        for b in branches:
            if b == "none": continue
            rows = {pol: {x["round"]: x for x in R[f"{s}|{b}|{pol}"]} for pol in ("none", "acc", "full")}
            for r in (25, 30):
                x = rows["none"][r]
                print(f"  s{s} {b:9s} r{r}: truth(vs prev)={x['regressed_dims']}  acc:{'R' if not rows['acc'][r]['approve'] else 'A'}"
                      f"{rows['acc'][r]['failed']}  full:{'R' if not rows['full'][r]['approve'] else 'A'}{rows['full'][r]['failed']}")
