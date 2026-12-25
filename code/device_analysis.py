"""RQ5: parse the ESP32-S3 log (esp32_log.txt) into outcome counts, step timings and memory figures; draws fig6.
usage: python device_analysis.py <esp32_log.txt> <out.json>"""
import json, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPECTED = ["INSTALLED", "INSTALLED", "GATE_REJECTED_SKIPPED", "ACC_TEST_FAIL_ROLLED_BACK", "CRIT_TEST_FAIL_ROLLED_BACK",
            "HASH_MISMATCH_REJECTED", "AUTH_FAIL_REJECTED", "ANTI_ROLLBACK_REJECTED", "INSTALLED"]
F = ["rep", "version", "model", "gate", "result", "total", "t_auth", "t_dl", "t_net", "t_hash", "t_write", "t_load", "t_act", "t_st",
     "t_rb", "acc", "crit", "bytes", "active_version", "t_ct", "acc_ok", "crit_ok", "counter"]


def parse(path):
    upd, inf, boot, intr, mem, net, info = [], [], [], [], [], [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        p = line.strip().split(",")
        if p[0] == "UPD" and len(p) == 24:
            d = dict(zip(F, p[1:]))
            for k in F:
                if k in ("model", "gate", "result"): continue
                d[k] = float(d[k]) if k in ("acc", "crit") else int(d[k])
            upd.append(d)
        elif p[0] == "INF": inf.append(dict(rep=int(p[1]), version=int(p[2]), n=int(p[3]), mean=float(p[4]), min=int(p[5]), med=int(p[6]), p95=int(p[7]), max=int(p[8])))
        elif p[0] == "BOOT" and len(p) >= 11: boot.append(dict(rep=int(p[1]), slot=p[3], ver=int(p[4]), hash=p[5], pending=int(p[6]), t_restore=int(p[7]), t_since_boot=int(p[8]), partial=int(p[9]), counter=int(p[10])))
        elif p[0] == "INTR": intr.append(dict(rep=int(p[1]), version=int(p[2]), bytes=int(p[4]), size=int(p[5])))
        elif p[0] == "MEM": mem.append(dict(stage=p[1], free=int(p[3]), min_free=int(p[5]), max_alloc=int(p[7])))
        elif p[0] == "NET": net.append(dict(rssi=int(p[4]), connect_ms=int(p[6])))
        elif p[0] == "INFO" and p[1] == "chip": info.append(p)
    return upd, inf, boot, intr, mem, net, info


def stats(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), median=float(np.median(v)), min=float(v.min()), max=float(v.max()), mean=float(v.mean()))


def main(path, out):
    upd, inf, boot, intr, mem, net, info = parse(path)
    reps = sorted({u["rep"] for u in upd})
    seq = {r: [u["result"] for u in upd if u["rep"] == r] for r in reps}
    match = {r: seq[r] == EXPECTED for r in reps}
    res = dict(n_updates=len(upd), reps=reps, all_as_expected=all(match.values()), per_rep_match=match,
               outcome_counts=dict(collections.Counter(u["result"] for u in upd)))
    by = collections.defaultdict(list)
    for u in upd: by[u["result"]].append(u)
    res["timing_ms"] = {}
    for r, us in by.items():
        res["timing_ms"][r] = {k: stats([u[k] / 1000 for u in us]) for k in ["total", "t_auth", "t_dl", "t_net", "t_hash", "t_write", "t_load", "t_act", "t_st", "t_ct", "t_rb"]}
    res["scores"] = {m: dict(acc=sorted({u["acc"] for u in upd if u["model"] == m and u["acc"] >= 0}),
                             crit=sorted({u["crit"] for u in upd if u["model"] == m and u["crit"] >= 0})) for m in "ABCTD"}
    res["inference_us"] = stats([i["mean"] for i in inf]); res["inference_p95_us"] = stats([i["p95"] for i in inf])
    res["inference_max_us"] = max(i["max"] for i in inf) if inf else None
    res["boot"] = dict(n=len(boot), all_hash_ok=all(b["hash"] == "hash_ok" for b in boot), restored_versions=[b["ver"] for b in boot],
                       t_restore_ms=stats([b["t_restore"] / 1000 for b in boot]) if boot else None,
                       t_since_boot_ms=stats([b["t_since_boot"] / 1000 for b in boot]) if boot else None,
                       partial_removed=sum(b["partial"] for b in boot))
    res["interrupts"] = dict(n=len(intr), bytes=stats([i["bytes"] for i in intr]) if intr else None, size=intr[0]["size"] if intr else None)
    res["memory"] = dict(min_free_heap=min(m["min_free"] for m in mem), boot_free=[m["free"] for m in mem if m["stage"] == "boot"][:1],
                         max_alloc_min=min(m["max_alloc"] for m in mem))
    res["net"] = dict(rssi=stats([n["rssi"] for n in net]), connect_ms=stats([n["connect_ms"] for n in net]))
    res["chip"] = info[0] if info else None
    res["counters_final"] = {r: [u["counter"] for u in upd if u["rep"] == r][-1] for r in reps}
    res["active_after_rejects"] = sorted({u["active_version"] % 10 for u in upd if u["result"] != "INSTALLED"})
    json.dump(res, open(out, "w"), indent=1)

    # fig6: median time per outcome, split into steps
    # drawn at the final width of 119 mm with 8 pt Arial-metric text; patterns in addition to colours
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    order = ["INSTALLED", "ACC_TEST_FAIL_ROLLED_BACK", "CRIT_TEST_FAIL_ROLLED_BACK", "HASH_MISMATCH_REJECTED", "AUTH_FAIL_REJECTED",
             "GATE_REJECTED_SKIPPED", "ANTI_ROLLBACK_REJECTED"]
    names = ["installed", "accuracy test failed,\nrolled back", "critical test failed,\nrolled back", "hash mismatch", "authentication failed",
             "gate-rejected, skipped", "replay rejected"]
    parts = [("t_dl", "download + hash + write", "#7F7F7F", ""), ("t_st", "accuracy test (100 images)", "#2E86C1", "////"),
             ("t_ct", "critical test (60 images)", "#C0392B", "xxxx"), ("other", "load, activate, roll back, other", "#D5D5D5", "")]
    fig, ax = plt.subplots(figsize=(119 / 25.4, 3.0), layout="constrained")
    for i, r in enumerate(order):
        if r not in by: continue
        med = {k: float(np.median([u[k] for u in by[r]])) / 1e6 for k in ["total", "t_dl", "t_st", "t_ct"]}
        med["other"] = max(0.0, med["total"] - med["t_dl"] - med["t_st"] - med["t_ct"])
        left = 0.0
        for k, lab, c, hp in parts:
            ax.barh(i, med[k], left=left, color=c, label=lab if i == 0 else None, height=0.62, hatch=hp, edgecolor="white", lw=0.3); left += med[k]
        ms = med["total"] * 1000
        ax.text(left + 0.4, i, f"{med['total']:.1f} s" if med["total"] >= 1 else (f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"), va="center", fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlabel("median time per release on the ESP32-S3 (s)")
    ax.set_xlim(0, 52); fig.legend(frameon=False, loc="outside lower center", ncol=2, handlelength=2.0, handleheight=1.0, columnspacing=1.5)
    fig.savefig("figures/Fig6.pdf"); fig.savefig("figures/Fig6.png", dpi=300)
    print(json.dumps({k: res[k] for k in ["n_updates", "all_as_expected", "outcome_counts"]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
