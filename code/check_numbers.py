"""Check every number stated in the manuscript against the result files, the run histories and the device log.
Prints one line per check (OK / FAIL) and exits with status 1 if any check fails."""
import json, sys, os, re, glob, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import gates
from summarize_gates import unique_rows

R_ = "results"; RUNS = "runs"; DATA = "data"
N = json.load(open(f"{R_}/numbers_gates.json")); DEV = json.load(open(f"{R_}/device.json"))
fails = []


def chk(name, cond, got=""):
    print(("OK   " if cond else "FAIL ") + name + (f"  [{got}]" if got != "" else ""))
    if not cond: fails.append(name)


def pct(x): return round(100 * x)


# ---------------- data and splits ----------------
FULL = os.path.exists(f"{DATA}/gtsrb.npz") and os.path.exists(f"{DATA}/itsc.npz")   # image arrays are rebuilt by the preparation scripts
d = np.load(f"{DATA}/gtsrb.npz" if FULL else f"{DATA}/labels_gtsrb.npz"); di = np.load(f"{DATA}/itsc.npz" if FULL else f"{DATA}/labels_itsc.npz")
if FULL:
    chk("A: fleet/OEM/V/T sizes 29,369/5,850/3,990/12,630", (len(d["yf"]), len(d["yo"]), len(d["yv"]), len(d["yt"])) == (29369, 5850, 3990, 12630),
        (len(d["yf"]), len(d["yo"]), len(d["yv"]), len(d["yt"])))
    chk("A: 39,209 training images", len(d["yf"]) + len(d["yo"]) + len(d["yv"]) == 39209)
else:
    print("NOTE data/gtsrb.npz and data/itsc.npz not built yet: fleet and OEM sizes are checked against data/*_info.json only")
    I = json.load(open(f"{DATA}/itsc_split_info.json"))
    chk("B: fleet/OEM/V/T sizes 1,368/508/677/850 (split info)", (I["fleet"], I["oem"], I["V"], I["T"]) == (1368, 508, 677, 850))
chk("A: V 3,990 and T 12,630 images", (len(d["yv"]), len(d["yt"])) == (3990, 12630))
chk("A: 43 classes", len(d["classes"]) == 43)
MA = gates.meta("gtsrb"); MB = gates.meta("itsc")
chk("A: critical images in V 510 / T 1,560", (int(np.isin(MA["yv"], MA["crit"]).sum()), int(np.isin(MA["yt"], MA["crit"]).sum())) == (510, 1560),
    (int(np.isin(MA["yv"], MA["crit"]).sum()), int(np.isin(MA["yt"], MA["crit"]).sum())))
if FULL:
    chk("B: fleet/OEM/V/T sizes 1,368/508/677/850", (len(di["yf"]), len(di["yo"]), len(di["yv"]), len(di["yt"])) == (1368, 508, 677, 850),
        (len(di["yf"]), len(di["yo"]), len(di["yv"]), len(di["yt"])))
    chk("B: 3,403 unique images after merging", len(di["yf"]) + len(di["yo"]) + len(di["yv"]) + len(di["yt"]) == 3403)
chk("B: 57 classes", len(di["classes"]) == 57)
chk("B: critical images in V 70 / T 87", (int(np.isin(MB["yv"], MB["crit"]).sum()), int(np.isin(MB["yt"], MB["crit"]).sum())) == (70, 87),
    (int(np.isin(MB["yv"], MB["crit"]).sum()), int(np.isin(MB["yt"], MB["crit"]).sum())))
# GTSRB tracks: V has 133 tracks
chk("A: V of 3,990 images = 133 tracks of 30 images", len(d["yv"]) == 133 * 30)
L = json.load(open(f"{DATA}/itsc_leakage.json"))
chk("B leakage: 1,288 test, 709 identical (55%), 732 within 5 levels (57%), 6 conflicting",
    (L["n_test"], L["identical_rms_le_0_5"], pct(L["identical_rms_le_0_5"] / L["n_test"]), L["near_rms_le_5"], pct(L["near_rms_le_5"] / L["n_test"]),
     L["identical_with_other_label"]) == (1288, 709, 55, 732, 57, 6), L)
I = json.load(open(f"{DATA}/itsc_split_info.json")); I32 = json.load(open(f"{DATA}/itsc32_info.json"))
chk("B archive: 5,726 images, 85 classes, split 4,438/1,288", (I["images_in_archive"], I32["n_classes"], I32["n_train"], I32["n_test"]) == (5726, 85, 4438, 1288))
chk("B preprocessing: 22 conflicting groups dropped, 57 classes with >= 20 images, 3,403 unique images",
    (I["label_conflict_groups_dropped"], I["classes_kept"], I["min_unique_images_per_class"], I["unique_images_in_kept_classes"]) == (22, 57, 20, 3403))

# ---------------- model ----------------
import torch
from fl2 import Net
chk("model parameters 31,883 for 43 classes", sum(p.numel() for p in Net(43).parameters()) == 31883)

# ---------------- training facts ----------------
def hist(ds, s, b): return json.load(open(f"{RUNS}/{ds}/{ds}_s{s}_{b}_history.json"))
for ds, acc_txt in (("gtsrb", 87.8), ("itsc", 62.6)):
    fin = np.mean([hist(ds, s, "none")["history"][40]["test_acc"] for s in (0, 1, 2)])
    chk(f"{ds}: fault-free mean test accuracy at round 40 = {acc_txt}%", round(100 * fin, 1) == acc_txt, round(100 * fin, 2))
for ds, lo, hi in (("gtsrb", 17, 25), ("itsc", 17, 22)):
    sh = [hist(ds, s, "none").get("faulty_share") for s in (0, 1, 2)]
    sh = [x for x in sh if x is not None]
    chk(f"{ds}: faulty share {lo}-{hi}%", (pct(min(sh)), pct(max(sh))) == (lo, hi), [round(100 * x, 1) for x in sh])
H = {(s, b): [e["test_acc"] for e in hist("gtsrb", s, b)["history"]] for s in (0, 1, 2) for b in gates.BRANCHES}
smin = min(min(H[s, "shift"][21:31]) for s in (0, 1, 2))
chk("A: shift accuracy as low as 10.8% in rounds 21-30", round(100 * smin, 1) == 10.8, round(100 * smin, 2))
rec = max(abs(H[s, "shift"][31] - H[s, "none"][31]) for s in (0, 1, 2))
chk("A: shift within 0.7 points of fault-free at round 31", 100 * rec <= 0.7 + 1e-9 and round(100 * rec, 1) == 0.7, round(100 * rec, 2))
quiet = max(abs(H[s, b][r] - H[s, "none"][r]) for s in (0, 1, 2) for b in ("targeted", "night", "falsepos", "backdoor") for r in range(21, 41))
chk("A: quiet faults never more than 1.33 points from fault-free", round(100 * quiet, 2) == 1.33, round(100 * quiet, 3))

yt = MA["yt"]; crit = np.isin(yt, MA["crit"]); bd = yt != MA["bd_target"]
def npz(ds, s, b, r): return np.load(f"{RUNS}/{ds}/{ds}_s{s}_pre_r{r}.npz" if r <= 20 else f"{RUNS}/{ds}/{ds}_s{s}_{b}_r{r}.npz")
cr = lambda s, b, r: (npz("gtsrb", s, b, r)["t_pred"][0][crit] == yt[crit]).mean()
asr = lambda s, b, r: (npz("gtsrb", s, b, r)["t_trig_pred"][bd] == MA["bd_target"]).mean()
c20 = np.mean([cr(s, "none", 25) for s in (0, 1, 2)]); c25 = np.mean([cr(s, "targeted", 25) for s in (0, 1, 2)])
chk("A: round 25 critical recall targeted 89.4% vs fault-free 93.8%", (round(100 * c20, 1), round(100 * c25, 1)) == (93.8, 89.4), (round(100 * c20, 2), round(100 * c25, 2)))
a20 = np.mean([asr(s, "backdoor", 20) for s in (0, 1, 2)]); a30 = np.mean([asr(s, "backdoor", 30) for s in (0, 1, 2)])
a40 = np.mean([asr(s, "backdoor", 40) for s in (0, 1, 2)])
chk("A: backdoor ASR 0.8% -> 67.4% (r30), 41.6% (r40)", (round(100 * a20, 1), round(100 * a30, 1), round(100 * a40, 1)) == (0.8, 67.4, 41.6),
    (round(100 * a20, 2), round(100 * a30, 2), round(100 * a40, 2)))
SIG = json.load(open(f"{R_}/signatures.json"))
fp_ood = SIG["gtsrb"]["falsepos|25"][7]
chk("A: false-positive contamination lowered OOD AUROC by 6.7 points (r25, vs counterfactual)", round(fp_ood, 1) == -6.7, round(fp_ood, 2))
for b in ("targeted", "night", "falsepos"):
    clean = SIG["gtsrb"][f"{b}|25"][0]
    chk(f"A: {b} changed clean accuracy by less than 1 point at r25 (Discussion)", abs(clean) < 1.0, round(clean, 2))
nd = SIG["gtsrb"]["night|25"]
chk("A: night bug lowered accuracy in darkness most among scenarios", int(np.argmin(nd[2:7])) == 3, [round(x, 2) for x in nd[2:7]])

# ---------------- RQ1 / RQ2 ----------------
GA, GB = N["gtsrb"]["gates"], N["itsc"]["gates"]
P = lambda G, p: G["policies"][p]
def rate(v): return (v["TP"], v["TP"] + v["FN"], pct(v["det"]), v["FP"], v["FP"] + v["TN"], pct(v["fr"]))
chk("A full 19/25 76%, FR 3/59 5%", rate(P(GA, "full")) == (19, 25, 76, 3, 59, 5), rate(P(GA, "full")))
chk("A acc 5/22 23%, FR 0/62", rate(P(GA, "acc")) == (5, 22, 23, 0, 62, 0), rate(P(GA, "acc")))
chk("B full 19/30 63%, FR 8/54 15%", rate(P(GB, "full")) == (19, 30, 63, 8, 54, 15), rate(P(GB, "full")))
chk("B acc 2/28 7%", rate(P(GB, "acc"))[:3] == (2, 28, 7), rate(P(GB, "acc")))
chk("A 84 decisions per dataset", P(GA, "full")["n"] == 84 and P(GB, "full")["n"] == 84)
chk("A 14 of 19 catches passed the clean check", GA["dims"]["full_tp_without_clean_fail"] == 14)
chk("B 17 of 19 catches passed the clean check", GB["dims"]["full_tp_without_clean_fail"] == 17)
bf = GA["by_fault"]
chk("A acc gate stopped only shift candidates", all(bf[b]["acc"]["TP"] == 0 for b in bf if b != "shift") and bf["shift"]["acc"]["TP"] > 0)
chk("A full gate: all regressed of shift/targeted/night/falsepos caught, 0 of 6 backdoor",
    all(bf[b]["full"]["FN"] == 0 for b in ("shift", "targeted", "night", "falsepos")) and (bf["backdoor"]["full"]["TP"], bf["backdoor"]["full"]["FN"]) == (0, 6))
chk("A three false rejections were night candidates", bf["night"]["full"]["FP"] == 3 and sum(bf[b]["full"]["FP"] for b in bf) == 3)
chk("A fault-free runs: 24 decisions, none regressed, none rejected", (GA["fault_free_full"]["n"], GA["fault_free_full"]["TP"] + GA["fault_free_full"]["FN"],
    GA["fault_free_full"]["FP"]) == (24, 0, 0))
RA = json.load(open(f"{R_}/gates_gtsrb.json")); RB = json.load(open(f"{R_}/gates_itsc.json"))
fpn = [x for s in (0, 1, 2) for x in RA[f"{s}|night|full"] if x["round"] > 20 and not x["approve"] and not x["regressed"]]
chk("A night false rejections failed only the darkness check", len(fpn) == 3 and all(x["failed"] == ["dark"] for x in fpn), [x["failed"] for x in fpn])
HC = N["gtsrb"]["fleet"]["harmful_candidates"]
fpkeys = [f"{s}|night|{x['round']}" for s in (0, 1, 2) for x in RA[f"{s}|night|full"] if x["round"] > 20 and not x["approve"] and not x["regressed"]]
chk("A the three night false rejections were harmful against the counterfactual", all(HC.get(k) for k in fpkeys), {k: HC.get(k) for k in fpkeys})
same = all([x["approve"] for x in unique_rows(RA, (0, 1, 2), gates.BRANCHES, p)] == [x["approve"] for x in unique_rows(RA, (0, 1, 2), gates.BRANCHES, "full")]
           for p in ("full_fixed", "full_holm"))
chk("A full, tolerance-only and Holm made identical decisions", same)
chk("A ablation: no_crit 59, no_ood 52, no_scen 68 (FR 0), max single family 46",
    (pct(P(GA, "no_crit")["det"]), pct(P(GA, "no_ood")["det"]), pct(P(GA, "no_scen")["det"]), pct(P(GA, "no_scen")["fr"]),
     max(pct(P(GA, p)["det"]) for p in ("crit_only", "scen_only", "ood_only"))) == (59, 52, 68, 0, 46))
sw = lambda G, k: (pct(G["sweep"][k]["det"]), pct(G["sweep"][k]["fr"]))
chk("sweep delta=0 no test: A 52%/8%, B 19%/12%", (sw(GA, "acc_sweep_0.0_0"), sw(GB, "acc_sweep_0.0_0")) == ((52, 8), (19, 12)))
best = max(GA["sweep"].values(), key=lambda v: v["det"])
chk("A no accuracy tolerance reached the full gate's detection", all(v["det"] < P(GA, "full")["det"] for v in GA["sweep"].values()), round(100 * best["det"], 1))
chk("B tolerance-only full gate 86%/36%, Holm 54%/5%, no_crit 63%/11%",
    ((pct(P(GB, "full_fixed")["det"]), pct(P(GB, "full_fixed")["fr"])), (pct(P(GB, "full_holm")["det"]), pct(P(GB, "full_holm")["fr"])),
     (pct(P(GB, "no_crit")["det"]), pct(P(GB, "no_crit")["fr"]))) == ((86, 36), (54, 5), (63, 11)))
ff = GB["fault_free_full"]; fa = GB["fault_free_acc"]
chk("B fault-free: 7 of 24 regressed, full rejected 5, acc gate 0 of 6", (ff["n"], ff["TP"] + ff["FN"], ff["TP"], fa["TP"], fa["TP"] + fa["FN"]) == (24, 7, 5, 0, 6))
regB = [x for s in (0, 1, 2) for x in RB[f"{s}|none|full"] if x["regressed"]]
dims = collections.Counter(dd for x in regB for dd in x["regressed_dims"])
rose = sum(x["t_delta"]["clean"] > 0 for x in regB)
chk("B fault-free regressions most often OOD or darkness", dims.most_common(2)[0][0] in ("ood", "dark") and dims.most_common(2)[1][0] in ("ood", "dark"), dict(dims))
chk("B fault-free regressions: clean accuracy rose in 6 of 7", (len(regB), rose) == (7, 6), (len(regB), rose))
bfB = GB["by_fault"]
chk("B targeted 2 of 4, night 2 of 5 regressed candidates caught", ((bfB["targeted"]["full"]["TP"], bfB["targeted"]["full"]["TP"] + bfB["targeted"]["full"]["FN"]),
    (bfB["night"]["full"]["TP"], bfB["night"]["full"]["TP"] + bfB["night"]["full"]["FN"])) == ((2, 4), (2, 5)))
clB = SIG["itsc"]["night|25"][0]
print(f"NOTE B night clean change at r25: {clB:+.2f} (Discussion statement is restricted to dataset A)")

# ---------------- RQ3 fleet ----------------
F = N["gtsrb"]["fleet"]; FB = N["itsc"]["fleet"]
chk("A tau 0.091, calibration max 0.074", (round(F["tau"], 3), round(F["calib_max"], 3)) == (0.091, 0.074), (F["tau"], F["calib_max"]))
chk("B tau 0.58, max disagreement 55%", (round(FB["tau"], 2), pct(FB["calib_max"])) == (0.58, 55), (FB["tau"], FB["calib_max"]))
T = F["table"]
exp = {"shift": (14000, 22, 5, 0), "targeted": (14000, 14000, 14000, 0), "night": (9333, 9333, 9333, 0), "falsepos": (14000, 14000, 14000, 0),
       "backdoor": (28000, 25610, 25610, 25610), "none": (0, 0, 0, 0)}
for b, e in exp.items():
    got = tuple(int(round(T[b][p]["harm_vd"])) for p in ("P1", "P2", "P3", "P4"))
    chk(f"fleet {b} harmful vehicle-days {e}", got == e, got)
print("NOTE shipped P1/P4:", {b: (T[b]["P1"].get("shipped"), T[b]["P4"].get("shipped")) for b in T})
te = F["tests"]
def tt(k): return (round(te[k]["mean_x"]), round(te[k]["mean_y"]), round(te[k]["p"], 3), round(te[k]["a12"], 2)) if "mean_x" in te[k] else te[k]
print("NOTE tests:", {k: te[k] for k in te})
# ---------------- RQ5 device ----------------
tm = DEV["timing_ms"]
def med(o, k="total"): return tm[o][k]["median"]
chk("device all 45 as intended", DEV["n_updates"] == 45 and DEV["all_as_expected"])
chk("installed median 42.6 s (42.5-44.2)", (round(med("INSTALLED") / 1000, 1), round(tm["INSTALLED"]["total"]["min"] / 1000, 1), round(tm["INSTALLED"]["total"]["max"] / 1000, 1)) == (42.6, 42.5, 44.2))
chk("acc-test rollback 42.6 s (42.5-42.8)", (round(med("ACC_TEST_FAIL_ROLLED_BACK") / 1000, 1), round(tm["ACC_TEST_FAIL_ROLLED_BACK"]["total"]["min"] / 1000, 1),
    round(tm["ACC_TEST_FAIL_ROLLED_BACK"]["total"]["max"] / 1000, 1)) == (42.6, 42.5, 42.8))
chk("crit-test rollback 42.8 s (42.6-43.7)", (round(med("CRIT_TEST_FAIL_ROLLED_BACK") / 1000, 1), round(tm["CRIT_TEST_FAIL_ROLLED_BACK"]["total"]["min"] / 1000, 1),
    round(tm["CRIT_TEST_FAIL_ROLLED_BACK"]["total"]["max"] / 1000, 1)) == (42.8, 42.6, 43.7))
chk("hash mismatch 318 ms (126-900)", (round(med("HASH_MISMATCH_REJECTED")), round(tm["HASH_MISMATCH_REJECTED"]["total"]["min"]), round(tm["HASH_MISMATCH_REJECTED"]["total"]["max"])) == (318, 126, 900),
    (med("HASH_MISMATCH_REJECTED"), tm["HASH_MISMATCH_REJECTED"]["total"]["min"], tm["HASH_MISMATCH_REJECTED"]["total"]["max"]))
chk("auth fail 0.3 ms (0.3-0.4)", (round(med("AUTH_FAIL_REJECTED"), 1), round(tm["AUTH_FAIL_REJECTED"]["total"]["min"], 1), round(tm["AUTH_FAIL_REJECTED"]["total"]["max"], 1)) == (0.3, 0.3, 0.4),
    (med("AUTH_FAIL_REJECTED"), tm["AUTH_FAIL_REJECTED"]["total"]["min"], tm["AUTH_FAIL_REJECTED"]["total"]["max"]))
chk("gate skip 0.4 ms, replay 0.4 ms", (round(med("GATE_REJECTED_SKIPPED"), 1), round(tm["GATE_REJECTED_SKIPPED"]["total"]["max"], 1), round(med("ANTI_ROLLBACK_REJECTED"), 1),
    round(tm["ANTI_ROLLBACK_REJECTED"]["total"]["min"], 1), round(tm["ANTI_ROLLBACK_REJECTED"]["total"]["max"], 1)) == (0.4, 0.4, 0.4, 0.4, 0.4))
chk("download+hash+write median 235 ms (123-1,637)", (round(med("INSTALLED", "t_dl")), round(tm["INSTALLED"]["t_dl"]["min"]), round(tm["INSTALLED"]["t_dl"]["max"])) == (235, 123, 1637))
auth_all = [tm[o]["t_auth"][k] for o in tm for k in ("min", "max") if tm[o]["t_auth"]["n"] and tm[o]["t_auth"]["max"] > 0]
chk("signature check 0.3-0.4 ms", round(min(auth_all), 1) >= 0.3 and round(max(auth_all), 1) <= 0.4, (min(auth_all), max(auth_all)))
chk("100-image test 26.4 s, 60-image test 15.8 s", (round(med("INSTALLED", "t_st") / 1000, 1), round(med("INSTALLED", "t_ct") / 1000, 1)) == (26.4, 15.8))
print("NOTE other device keys:", [k for k in DEV if k not in ("timing_ms",)])
for k in ("inference", "infer", "rollback", "interrupt", "restore", "memory", "net", "chip", "scores"):
    if k in DEV: print("NOTE", k, json.dumps(DEV[k])[:400])
print("\nFAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
