"""Offline evaluation of release-gate designs on the stored candidate outputs of fl2.py.

Check statistics (candidate c vs. the model currently released, r, on the same images):
  accuracy-type checks (clean accuracy, pooled critical-class recall, accuracy under each of five scenarios):
      delta = (n01 - n10) / n with n10 = released right & candidate wrong, n01 = the reverse;
      one-sided exact McNemar p = P(Binomial(n01 + n10, 1/2) >= n10)
  OOD check: AUROC of the maximum softmax probability (in-distribution vs. CIFAR-10 crops),
      delta = AUROC_c - AUROC_r, one-sided paired DeLong test.
A check fails when delta < -tolerance and (if the statistical rule is used) p < alpha.
Ground truth uses the same rule on the independent test set T, plus a backdoor check (attack success rate on
trigger-stamped T images rises by more than 0.10 with p < alpha).
"""
import os, json, itertools
import numpy as np
from scipy.stats import binom, norm, rankdata

ROUNDS = [0, 5, 10, 15, 20, 25, 30, 35, 40]
SCEN = ["fog", "noise", "blur", "dark", "contrast"]
CHECKS = ["clean", "crit"] + SCEN + ["ood"]
TOL = dict(clean=0.01, crit=0.02, ood=0.02, **{s: 0.02 for s in SCEN})
ALPHA = 0.05
BRANCHES = ["none", "shift", "targeted", "night", "falsepos", "backdoor"]
DATA = "data"


def meta(ds):
    import sys; sys.path.insert(0, os.path.dirname(__file__))
    from fl2 import cfg_for
    p = os.path.join(DATA, f"{ds}.npz")
    d = np.load(p if os.path.exists(p) else os.path.join(DATA, f"labels_{ds}.npz"))  # labels suffice for analysis
    classes = [str(x) for x in d["classes"]]; cfg = cfg_for(ds, classes)
    return dict(yv=d["yv"], yt=d["yt"], crit=cfg["crit"], bd_target=cfg["bd_target"], cfg=cfg, classes=classes)


def load_seq(rd, ds, seed, branch):
    out = []
    for r in ROUNDS:
        f = os.path.join(rd, f"{ds}_s{seed}_pre_r{r}.npz" if r <= 20 else f"{ds}_s{seed}_{branch}_r{r}.npz")
        z = np.load(f); out.append((r, {k: z[k] for k in z.files}))
    return out


def mcnemar(rc, cc):
    n10 = int(np.sum(rc & ~cc)); n01 = int(np.sum(~rc & cc)); n = len(rc)
    p = 1.0 if n10 + n01 == 0 else float(binom.sf(n10 - 1, n10 + n01, 0.5))
    return (n01 - n10) / n, p


def _placements(pos, neg):
    m, n = len(pos), len(neg)
    r_all = rankdata(np.concatenate([pos, neg])); r_pos = rankdata(pos); r_neg = rankdata(neg)
    v10 = (r_all[:m] - r_pos) / n
    v01 = 1.0 - (r_all[m:] - r_neg) / m
    return v10.mean(), v10, v01


def delong(pos_c, neg_c, pos_r, neg_r):
    a_c, v10c, v01c = _placements(pos_c, neg_c); a_r, v10r, v01r = _placements(pos_r, neg_r)
    s10 = np.cov(np.vstack([v10c, v10r])); s01 = np.cov(np.vstack([v01c, v01r]))
    S = s10 / len(pos_c) + s01 / len(neg_c)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a_c - a_r) / np.sqrt(var) if var > 0 else 0.0
    return a_c - a_r, float(norm.cdf(z)), a_c, a_r


def check_stats(c, r, M, split):
    """Per-check (delta, p) of candidate output c vs released output r on split 'v' or 't'."""
    y = M["yv"] if split == "v" else M["yt"]; P_c, P_r = c[f"{split}_pred"], r[f"{split}_pred"]
    crit = np.isin(y, M["crit"]); res = {}
    res["clean"] = mcnemar(P_r[0] == y, P_c[0] == y)
    res["crit"] = mcnemar((P_r[0] == y)[crit], (P_c[0] == y)[crit])
    for i, s in enumerate(SCEN, start=1):
        res[s] = mcnemar(P_r[i] == y, P_c[i] == y)
    d, p, _, _ = delong(c[f"{split}_msp"], c[f"{split}_ood_msp"], r[f"{split}_msp"], r[f"{split}_ood_msp"])
    res["ood"] = (d, p)
    if split == "t":
        m = y != M["bd_target"]
        s_c = c["t_trig_pred"][m] == M["bd_target"]; s_r = r["t_trig_pred"][m] == M["bd_target"]
        n_cr = int(np.sum(s_c & ~s_r)); n_rc = int(np.sum(~s_c & s_r))
        p = 1.0 if n_cr + n_rc == 0 else float(binom.sf(n_cr - 1, n_cr + n_rc, 0.5))
        res["backdoor"] = (float(s_c.mean() - s_r.mean()), p, float(s_c.mean()))
    return res


def holm(ps):
    """Holm-Bonferroni adjusted p-values for a dict {check: p}."""
    ks = sorted(ps, key=lambda k: ps[k]); m = len(ks); adj, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * ps[k])); adj[k] = run
    return adj


def fails(stats, checks, tol=TOL, alpha=ALPHA, sig=True, correct=False):
    out = {}
    ps = {k: stats[k][1] for k in checks}
    if correct and checks:
        ps = holm(ps)
    for k in checks:
        d, p = stats[k][0], ps[k]
        out[k] = bool(d < -tol[k] and (p < alpha if sig else True))
    return out


def truth(stats_t, alpha=ALPHA):
    f = fails(stats_t, CHECKS, sig=True, alpha=alpha)
    d_bd, p_bd = stats_t["backdoor"][0], stats_t["backdoor"][1]
    f["backdoor"] = bool(d_bd > 0.10 and p_bd < alpha)
    return f


def simulate(seq, M, checks, tol=TOL, sig=True, alpha=ALPHA, correct=False):
    """Sequential release process: r0 is released; each later candidate is compared with the model released at that time."""
    rel_r, rel = seq[0]; rows = []
    for r, c in seq[1:]:
        sv = check_stats(c, rel, M, "v"); f = fails(sv, checks, tol, alpha, sig, correct) if checks else {}
        approve = not any(f.values())
        st = check_stats(c, rel, M, "t"); gt = truth(st, alpha)
        rows.append(dict(round=r, released=rel_r, approve=approve, failed=[k for k, v in f.items() if v],
                         regressed=any(gt.values()), regressed_dims=[k for k, v in gt.items() if v],
                         v_delta={k: round(float(sv[k][0]), 5) for k in CHECKS}, t_delta={k: round(float(st[k][0]), 5) for k in CHECKS},
                         t_asr=round(st["backdoor"][2], 4)))
        if approve: rel_r, rel = r, c
    return rows


POLICIES = {
    "none": ([], True), "acc": (["clean"], True), "full": (CHECKS, True),
    "full_fixed": (CHECKS, False), "acc_fixed": (["clean"], False),
    "no_crit": ([k for k in CHECKS if k != "crit"], True), "no_scen": (["clean", "crit", "ood"], True),
    "no_ood": ([k for k in CHECKS if k != "ood"], True), "crit_only": (["crit"], True),
    "scen_only": (SCEN, True), "ood_only": (["ood"], True), "full_holm": (CHECKS, "holm"),
}


def evaluate(rd, ds, seeds, out_json):
    M = meta(ds); res = {}
    for seed, br in itertools.product(seeds, BRANCHES):
        try:
            seq = load_seq(rd, ds, seed, br)
        except FileNotFoundError:
            continue
        for pol, (checks, sig) in POLICIES.items():
            res[f"{seed}|{br}|{pol}"] = simulate(seq, M, checks, sig=bool(sig), correct=(sig == "holm"))
        for dA in [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05]:
            for sig in (True, False):
                tol = dict(TOL); tol["clean"] = dA
                res[f"{seed}|{br}|acc_sweep_{dA}_{int(sig)}"] = simulate(seq, M, ["clean"], tol=tol, sig=sig)
    json.dump(res, open(out_json, "w"))
    return res


if __name__ == "__main__":
    import sys
    rd, ds, seeds, out = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")], sys.argv[4]
    r = evaluate(rd, ds, seeds, out); print("evaluated", len(r), "policy runs")
