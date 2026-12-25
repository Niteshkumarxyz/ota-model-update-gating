"""LaTeX rows for Tables 4-6 straight from results/numbers_gates.json (no hand transcription)."""
import json
N = json.load(open("results/numbers_gates.json"))
pct = lambda x: f"{100 * x:.0f}"


def ci(c):
    return f"{pct(c[0])}--{pct(c[1])}"


def rq1():
    rows = []
    names = {"none": "No gate", "acc": "Accuracy only", "full": "Full gate"}
    for ds, lab in (("gtsrb", "Dataset A"), ("itsc", "Dataset B")):
        rows.append(r"\multicolumn{5}{l}{\textit{" + lab + r"}} \\")
        for p in ["none", "acc", "full"]:
            v = N[ds]["gates"]["policies"][p]
            reg = v["TP"] + v["FN"]; ok = v["FP"] + v["TN"]
            rows.append(f"\\quad {names[p]} & {v['TP']}/{reg} & {pct(v['det'])} ({ci(v['det_ci'])}) & {v['FP']}/{ok} & {pct(v['fr'])} ({ci(v['fr_ci'])})" + r" \\")
    return "\n".join(rows)


def rq2():
    names = [("full", "Full gate (8 checks, paired test)"), ("full_holm", "Full gate, Holm-corrected"), ("full_fixed", "Full gate, tolerance only"),
             ("no_crit", "Without critical check"), ("no_scen", "Without scenario checks"), ("no_ood", "Without OOD check"),
             ("crit_only", "Critical check only"), ("scen_only", "Scenario checks only"), ("ood_only", "OOD check only"),
             ("acc", r"Accuracy only, $\delta=1$"), ("acc_sweep_0.0_1", r"Accuracy only, $\delta=0$, paired test"),
             ("acc_sweep_0.0_0", r"Accuracy only, $\delta=0$, tolerance only")]
    rows = []
    for p, lab in names:
        cells = []
        for ds in ["gtsrb", "itsc"]:
            G = N[ds]["gates"]; v = G["policies"].get(p) or G["sweep"][p]
            cells.append(f"{pct(v['det'])} & {pct(v['fr'])}")
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def rq3():
    F = N["gtsrb"]["fleet"]["table"]; names = {"shift": "Shift", "targeted": "Targeted", "night": "Night", "falsepos": "False positive",
                                               "backdoor": "Backdoor", "none": "Fault-free"}
    rows = []
    for b in ["shift", "targeted", "night", "falsepos", "backdoor"]:
        rows.append(f"{names[b]} & " + " & ".join(f"{F[b][p]['harm_vd']:,.0f}" for p in ["P1", "P2", "P3", "P4"]) + " & "
                    + " & ".join(f"{F[b][p]['shipped']:.1f}" for p in ["P1", "P4"]) + r" \\")
    rows.append(r"\midrule")
    rows.append("Fault-free & " + " & ".join(f"{F['none'][p]['harm_vd']:,.0f}" for p in ["P1", "P2", "P3", "P4"]) + " & "
                + " & ".join(f"{F['none'][p]['shipped']:.1f}" for p in ["P1", "P4"]) + r" \\")
    return "\n".join(rows)


if __name__ == "__main__":
    out = dict(rq1=rq1(), rq2=rq2(), rq3=rq3())
    json.dump(out, open("results/table_rows.json", "w"), indent=1)
    for k, v in out.items(): print("%%", k); print(v)
