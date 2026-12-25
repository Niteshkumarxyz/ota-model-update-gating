"""Fleet rollout simulation for release policies P1-P4 on the stored candidate outputs of fl2.py.

Fleet: 1,000 vehicles, 200 sign observations per vehicle-day, field mix W = 70 % clean + 6 % for each of the five
scenarios, evaluated on the test set T (predictions saved by fl2.save_candidate). The fleet starts on the round-5
release; candidates r10..r40 arrive one per 7-day cycle.
  P1  big-bang: every candidate goes to 100 % at once, no monitor
  P2  staged rollout (1 %, 10 %, 50 % for one day each, then 100 %) with a shadow-disagreement monitor that halts the
      rollout and rolls back when the daily disagreement rate with the incumbent exceeds tau
  P3  accuracy-only release gate, then P2
  P4  full release gate, then P2
A model is 'harmful' when, on T, it regresses against the fault-free counterfactual model of the same seed and round
(same rule as the gate's ground truth, gates.truth).
"""
import os, json, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import gates

NV, NOBS, L = 1000, 200, 7
STAGES = [0.01, 0.10, 0.50]
W = np.array([0.70] + [0.06] * 5)
CANDS = [10, 15, 20, 25, 30, 35, 40]


def load_all(rd, ds, seed, branch):
    return dict(gates.load_seq(rd, ds, seed, branch))


class Fleet:
    def __init__(self, rd, ds, seeds, branches=gates.BRANCHES):
        self.M = gates.meta(ds); self.ds = ds
        self.out = {(s, b): load_all(rd, ds, s, b) for s in seeds for b in branches}
        yt = self.M["yt"]; crit = np.isin(yt, self.M["crit"])
        self.err, self.cerr, self.harm, self.harm_dims = {}, {}, {}, {}
        for (s, b), seq in self.out.items():
            for r, o in seq.items():
                wrong = o["t_pred"] != yt
                self.err[s, b, r] = float(W @ wrong.mean(1))
                self.cerr[s, b, r] = float(W @ (wrong & crit).mean(1))
                if b == "none" or r <= 20:
                    self.harm[s, b, r] = False; self.harm_dims[s, b, r] = []
                else:
                    gt = gates.truth(gates.check_stats(o, self.out[s, "none"][r], self.M, "t"))
                    self.harm_dims[s, b, r] = [k for k, v in gt.items() if v]; self.harm[s, b, r] = bool(self.harm_dims[s, b, r])
        self._gate, self._dis = {}, {}

    def dis(self, s, b, a, c):
        k = (s, b, a, c)
        if k not in self._dis:
            o = self.out[s, b]; self._dis[k] = float(W @ (o[a]["t_pred"] != o[c]["t_pred"]).mean(1))
        return self._dis[k]

    def gate(self, s, b, c, inc, checks):
        k = (s, b, c, inc, tuple(checks))
        if k not in self._gate:
            o = self.out[s, b]; st = gates.check_stats(o[c], o[inc], self.M, "v")
            self._gate[k] = not any(gates.fails(st, checks).values())
        return self._gate[k]

    def calibrate_tau(self, seeds, n=2000):
        ps = [self.dis(s, "none", c, c - 5) for s in seeds for c in CANDS]
        p = max(ps)
        return p + 3 * np.sqrt(p * (1 - p) / n), ps

    def run(self, s, b, policy, tau, rng):
        inc = 5; tot = dict(obs=0, errors=0.0, crit_errors=0.0, harm_vd=0, shipped=0, rejected=0, halts=0, halts_harm=0,
                            halts_ok=0, harm_shipped=0, harm_rejected=0, harm_reached=0)
        for c in CANDS:
            if policy == "P3" and not self.gate(s, b, c, inc, ["clean"]):
                tot["rejected"] += 1; tot["harm_rejected"] += self.harm[s, b, c]; sched = [0.0] * L
            elif policy == "P4" and not self.gate(s, b, c, inc, gates.CHECKS):
                tot["rejected"] += 1; tot["harm_rejected"] += self.harm[s, b, c]; sched = [0.0] * L
            elif policy == "P1":
                sched = [1.0] * L
            else:
                sched = STAGES + [1.0] * (L - len(STAGES))
            p_d = self.dis(s, b, c, inc); halted = False; reached = False
            for day in range(L):
                f = 0.0 if halted else sched[day]
                nc = int(round(f * NV)); ni = NV - nc
                if nc > 0: reached = True
                tot["obs"] += NV * NOBS
                tot["errors"] += NOBS * (nc * self.err[s, b, c] + ni * self.err[s, b, inc])
                tot["crit_errors"] += NOBS * (nc * self.cerr[s, b, c] + ni * self.cerr[s, b, inc])
                tot["harm_vd"] += nc * self.harm[s, b, c] + ni * self.harm[s, b, inc]
                if policy != "P1" and nc > 0 and not halted:
                    if rng.binomial(nc * NOBS, p_d) / (nc * NOBS) > tau:
                        halted = True; tot["halts"] += 1
                        tot["halts_harm" if self.harm[s, b, c] else "halts_ok"] += 1
            tot["harm_reached"] += bool(reached and self.harm[s, b, c])
            if any(x > 0 for x in sched) and not halted:
                tot["shipped"] += 1; tot["harm_shipped"] += self.harm[s, b, c]; inc = c
        tot["final"] = inc; tot["final_acc"] = 1 - self.err[s, b, inc]; tot["final_harm"] = self.harm[s, b, inc]
        tot["field_acc"] = 1 - tot["errors"] / tot["obs"]; tot["crit_err_per_1e6"] = 1e6 * tot["crit_errors"] / tot["obs"]
        return tot


def main(rd, ds, seeds, out_json, reps=200):
    F = Fleet(rd, ds, seeds)
    tau, ps = F.calibrate_tau(seeds)
    res = dict(tau=tau, calib_p=ps, harm={f"{s}|{b}|{r}": F.harm_dims[s, b, r] for (s, b, r) in F.harm_dims},
               err={f"{s}|{b}|{r}": F.err[s, b, r] for (s, b, r) in F.err}, cerr={f"{s}|{b}|{r}": F.cerr[s, b, r] for (s, b, r) in F.cerr},
               runs={})
    for s in seeds:
        for b in gates.BRANCHES:
            for pol in ["P1", "P2", "P3", "P4"]:
                rng = np.random.default_rng(1000 * s + 17)
                rows = [F.run(s, b, pol, tau, rng) for _ in range(reps)]
                res["runs"][f"{s}|{b}|{pol}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                res["runs"][f"{s}|{b}|{pol}"]["harm_vd_sd"] = float(np.std([r["harm_vd"] for r in rows]))
    json.dump(res, open(out_json, "w"), indent=1)
    return res


if __name__ == "__main__":
    rd, ds, seeds, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
    r = main(rd, ds, seeds, out); print("tau", round(r["tau"], 4), "runs", len(r["runs"]))
