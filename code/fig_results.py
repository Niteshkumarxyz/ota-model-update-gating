"""Figures 2-5 of the manuscript, drawn at the final width of 119 mm (4.685 in) that Springer asks for in small-format
journals, with 8 pt Arial-metric text (Liberation Sans) and patterns in addition to colours.
fig2: test accuracy, critical recall and backdoor attack success over rounds (dataset A, mean of 3 seeds)
fig3: per-check change on the gate set for the round-25 candidates (both datasets)
fig4: detection vs false rejection of the gate variants (both datasets)
fig5: fleet exposure to harmful models by fault type and policy (dataset A)"""
import json, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import gates

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "hatch.linewidth": 0.6,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
FIGW = 119 / 25.4   # final figure width in inches
RUNS, RES, OUT, PNG = "runs", "results", "figures", "figures"
BR = ["none", "shift", "targeted", "night", "falsepos", "backdoor"]
NAME = {"none": "fault-free", "shift": "shift", "targeted": "targeted", "night": "night", "falsepos": "false positive", "backdoor": "backdoor"}
COL = {"none": "#222222", "shift": "#7F7F7F", "targeted": "#C0392B", "night": "#2E86C1", "falsepos": "#B9770E", "backdoor": "#7D3C98"}
LS = {"none": "-", "shift": ":", "targeted": "-", "night": "--", "falsepos": "-.", "backdoor": (0, (5, 1))}
MK = {"none": "o", "shift": "x", "targeted": "s", "night": "^", "falsepos": "D", "backdoor": "v"}
SEEDS = [0, 1, 2]


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{PNG}/{name}.png", dpi=300); plt.close(fig)


def fig2(ds="gtsrb"):
    M = gates.meta(ds); yt = M["yt"]; crit = np.isin(yt, M["crit"]); bd = yt != M["bd_target"]
    fig, axs = plt.subplots(1, 3, figsize=(FIGW, 2.7), layout="constrained")
    shift_min = 1.0
    for b in BR:
        accs = np.array([[e["test_acc"] for e in json.load(open(f"{RUNS}/{ds}/{ds}_s{s}_{b}_history.json"))["history"]] for s in SEEDS])
        acc = accs.mean(0)
        if b == "shift": shift_min = accs[:, 21:31].min()
        rr = list(range(0, 41, 5)); cr, asr = [], []
        for r in rr:
            cs, a_s = [], []
            for s in SEEDS:
                z = np.load(f"{RUNS}/{ds}/{ds}_s{s}_pre_r{r}.npz" if r <= 20 else f"{RUNS}/{ds}/{ds}_s{s}_{b}_r{r}.npz")
                cs.append((z["t_pred"][0][crit] == yt[crit]).mean()); a_s.append((z["t_trig_pred"][bd] == M["bd_target"]).mean())
            cr.append(np.mean(cs)); asr.append(np.mean(a_s))
        kw = dict(color=COL[b], ls=LS[b], lw=1.0, label=NAME[b])
        axs[0].plot(range(len(acc)), 100 * acc, **kw)
        axs[1].plot(rr, 100 * np.array(cr), marker=MK[b], ms=2.5, **kw)
        axs[2].plot(rr, 100 * np.array(asr), marker=MK[b], ms=2.5, **kw)
    for ax, t in zip(axs, ["a  Test accuracy", "b  Critical recall", "c  Backdoor success"]):
        ax.axvspan(20.5, 30.5, color="#EEEEEE", zorder=0); ax.set_title(t); ax.set_xlabel("round"); ax.set_xticks([0, 10, 20, 30, 40])
    axs[0].set_ylabel("% of test images"); axs[0].set_ylim(60, 92); axs[1].set_ylim(60, 100); axs[2].set_ylim(0, 100)
    axs[0].annotate(f"shift falls\nto {100 * shift_min:.0f}%", xy=(20.8, 61), xytext=(10.5, 62.5), fontsize=8, color="#444444", ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=COL["shift"], lw=0.7, mutation_scale=6))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, handlelength=2.4, columnspacing=1.2)
    save(fig, "Fig2")


def signatures(ds, rounds=(25,)):
    """Change of each metric on T for the faulty candidate vs. the fault-free counterfactual of the same seed and round."""
    M = gates.meta(ds); out = {}
    for b in BR[1:]:
        for r in rounds:
            rows = []
            for s in SEEDS:
                c = dict(np.load(f"{RUNS}/{ds}/{ds}_s{s}_{b}_r{r}.npz")); cf = dict(np.load(f"{RUNS}/{ds}/{ds}_s{s}_none_r{r}.npz"))
                st = gates.check_stats(c, cf, M, "t")
                rows.append([st[k][0] for k in gates.CHECKS] + [st["backdoor"][0]])
            out[(b, r)] = np.mean(rows, 0) * 100
    return out


def fig3():
    N = json.load(open(f"{RES}/numbers_gates.json"))
    rows = ["clean", "critical", "fog", "noise", "blur", "dark", "contrast", "OOD (AUROC)", "backdoor success"]
    colsn = ["shift", "targeted", "night", "false positive", "backdoor"]
    fig, axs = plt.subplots(1, 2, figsize=(FIGW, 3.7), layout="constrained")
    sig_all = {}
    for ax, ds, t in zip(axs, ["gtsrb", "itsc"], ["a  Dataset A", "b  Dataset B"]):
        sig = signatures(ds); sig_all[ds] = {f"{b}|{r}": v.tolist() for (b, r), v in sig.items()}
        W = N[ds]["gates"]["window"]; seeds = N[ds]["gates"]["seeds"]
        mat = np.array([sig[(b, 25)] for b in BR[1:]]).T            # rows: metrics, columns: faults
        disp = mat.copy(); disp[-1] = -disp[-1]                      # a rise in backdoor success is harm (red)
        ax.imshow(np.clip(disp, -10, 10), cmap="RdBu", vmin=-10, vmax=10, aspect="auto", extent=(-0.5, 4.5, 8.5, -0.5))
        for j in range(mat.shape[1]):
            for i in range(mat.shape[0]):
                v = mat[i, j]; s_ = f"{v:+.0f}" if abs(v) >= 9.5 else ("0.0" if abs(v) < 0.05 else f"{v:+.1f}")
                ax.text(j, i, s_, ha="center", va="center", fontsize=7.5, color="white" if abs(disp[i, j]) > 6 else "black")
            b = BR[1:][j]
            nacc = sum(not W[f"{s}|{b}|acc|25"]["approve"] for s in seeds); nfull = sum(not W[f"{s}|{b}|full|25"]["approve"] for s in seeds)
            ax.text(j, 9.2, f"{nacc}/{len(seeds)}", ha="center", va="center", fontsize=8)
            ax.text(j, 10.1, f"{nfull}/{len(seeds)}", ha="center", va="center", fontsize=8, fontweight="bold")
        ax.set_ylim(10.6, -0.5); ax.set_xlim(-0.5, 4.5)
        ax.set_yticks(list(range(9)) + [9.2, 10.1])
        ax.set_yticklabels(rows + ["accuracy gate rejects", "full gate rejects"] if ds == "gtsrb" else [])
        ax.set_xticks(range(5)); ax.set_xticklabels(colsn, rotation=35, ha="left", rotation_mode="anchor"); ax.xaxis.tick_top()
        ax.set_title(t, pad=4); ax.spines[:].set_visible(False); ax.tick_params(length=0)
        ax.axhline(8.62, color="#999999", lw=0.6)
    json.dump(sig_all, open(f"{RES}/signatures.json", "w"), indent=1)
    save(fig, "Fig3")


def fig4():
    N = json.load(open(f"{RES}/numbers_gates.json"))
    fig, axs = plt.subplots(1, 2, figsize=(FIGW, 3.9), layout="constrained", sharey=True)
    for ax, ds, t in zip(axs, ["gtsrb", "itsc"], ["a  Dataset A", "b  Dataset B"]):
        G = N[ds]["gates"]
        for sig, ls, lab in ((1, "-", "accuracy only, with test"), (0, "--", "accuracy only, tolerance only")):
            pts = sorted(((k, v) for k, v in G["sweep"].items() if k.endswith(f"_{sig}")), key=lambda kv: float(kv[0].split("_")[2]))
            ax.plot([100 * v["fr"] for _, v in pts], [100 * v["det"] for _, v in pts], ls=ls, color="#7F7F7F", marker="o", ms=2.2, lw=0.9, label=lab)
        mk = {"acc": ("s", "#7F7F7F", "accuracy only (δ = 1)"), "full": ("*", "#C0392B", "full gate"), "full_holm": ("P", "#2E86C1", "full, Holm"),
              "full_fixed": ("X", "#B9770E", "full, tolerance only"), "no_crit": ("$c$", "#222222", "without critical"),
              "no_scen": ("$s$", "#222222", "without scenarios"), "no_ood": ("$o$", "#222222", "without OOD")}
        for p, (m, c, lab) in mk.items():
            v = G["policies"][p]; ax.plot(100 * v["fr"], 100 * v["det"], ls="none", marker=m, color=c, ms=6 if p == "full" else 4.5, label=lab)
        ax.set_title(t); ax.set_xlabel("false-rejection rate (%)"); ax.set_xlim(-2, 40); ax.set_ylim(-3, 103)
        d0 = G["sweep"]["acc_sweep_0.0_0"]; ax.annotate("δ = 0", (100 * d0["fr"], 100 * d0["det"]), xytext=(4, -9), textcoords="offset points", fontsize=8, color="#444444")
        d5 = G["sweep"]["acc_sweep_0.05_0"]; ax.annotate("δ = 5", (100 * d5["fr"], 100 * d5["det"]), xytext=(4, -9), textcoords="offset points", fontsize=8, color="#444444")
    axs[0].set_ylabel("detection rate (%)")
    GA = N["gtsrb"]["gates"]["policies"]
    if all(abs(GA[p]["det"] - GA["full"]["det"]) < 1e-9 and abs(GA[p]["fr"] - GA["full"]["fr"]) < 1e-9 for p in ("full_holm", "full_fixed")):
        axs[0].annotate("full gate, Holm and\ntolerance only coincide", (100 * GA["full"]["fr"] + 0.8, 100 * GA["full"]["det"] + 1.5),
                        xytext=(9, 88), fontsize=8, color="#444444", arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.5)
    save(fig, "Fig4")


def fig5(ds="gtsrb"):
    N = json.load(open(f"{RES}/numbers_gates.json"))[ds]["fleet"]
    pol = ["P1", "P2", "P3", "P4"]; pl = ["P1 big-bang", "P2 staged + monitor", "P3 accuracy gate + P2", "P4 full gate + P2"]
    pc = ["#BBBBBB", "#7F7F7F", "#2E86C1", "#C0392B"]; ph = ["", "////", "....", "xxxx"]
    fig, ax = plt.subplots(figsize=(FIGW, 3.0), layout="constrained")
    x = np.arange(5); w = 0.2
    for i, (p, l, c, hp) in enumerate(zip(pol, pl, pc, ph)):
        v = [N["table"][b][p]["harm_vd"] / 1000 for b in BR[1:]]
        ax.bar(x + (i - 1.5) * w, v, w, color=c, label=l, edgecolor="white", lw=0.3, hatch=hp)
        for xi, vi in zip(x + (i - 1.5) * w, v):
            if vi < 1: ax.text(xi, vi + 0.4, "0" if vi * 1000 < 0.5 else f"{vi * 1000:.0f}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels([NAME[b] for b in BR[1:]]); ax.set_ylabel("vehicle-days on harmful\nmodels (thousands)")
    ax.set_ylim(0, 30)
    fig.legend(loc="outside upper center", ncol=2, frameon=False, handlelength=2.0, handleheight=1.0, columnspacing=1.5)
    save(fig, "Fig5")


if __name__ == "__main__":
    which = sys.argv[1:] or ["2", "3", "4", "5"]
    for w in which: globals()[f"fig{w}"]()
    print("done", which)
