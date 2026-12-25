"""Build the int8 model blobs and the signed release list for the version-2 ESP32-S3 experiment.

usage: python make_releases_v2.py --A a.pt --B b.pt --C c.pt --T t.pt --D d.pt --out <server www folder> [--reps 5]

Blob format (unchanged from version 1): "FLM1" | uint32 tag | uint32 payload | per layer: int8 w | f32 scale | f32 bias.
Per repetition the release list holds nine releases (v = 10 * rep):
  v+1  A  gate approved                      -> first install
  v+2  B  gate approved                      -> normal update
  v+3  C  gate rejected                      -> device skips it without downloading
  v+4  C  marked approved (escaped model)    -> on-device accuracy test must roll it back
  v+5  T  marked approved (escaped model)    -> passes the accuracy test, critical-class test must roll it back
  v+6  B  tampered file                      -> SHA-256 mismatch
  v+7  C  metadata signed with a wrong key   -> HMAC failure
  v+1  A  genuine but old release (replay)   -> anti-rollback counter rejects it
  v+9  D  gate approved                      -> interrupted once by a reset at 50 % of the download, then installed
Before writing anything, the script runs the dequantized models (the arithmetic of the C engine) on the 100 self-test
and 60 critical-class images and checks that every acceptance-test outcome above is what the device will see.
"""
import argparse, hashlib, hmac, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from make_releases import KEY, blob, dequantized_state, sign          # version-1 quantizer and signer (unchanged)
from fl2 import Net

ST_MIN_ACC, ST_MAX_DROP, CT_MIN, CT_MAX_DROP = 0.75, 0.03, 0.70, 0.10


def device_scores(st, X, y, st_idx, ct_idx):
    m = Net(43); m.load_state_dict(dequantized_state(st)); m.eval()
    with torch.no_grad():
        p = lambda idx: m(torch.from_numpy(X[idx]).float().div(255).unsqueeze(1)).argmax(1).numpy()
        return float((p(st_idx) == y[st_idx]).mean()), float((p(ct_idx) == y[ct_idx]).mean())


def accept(cand, prev):
    need_a = ST_MIN_ACC if prev is None else max(ST_MIN_ACC, prev[0] - ST_MAX_DROP)
    need_c = CT_MIN if prev is None else max(CT_MIN, prev[1] - CT_MAX_DROP)
    return cand[0] >= need_a - 1e-6, cand[1] >= need_c - 1e-6


def main():
    ap = argparse.ArgumentParser()
    for k in "ABCTD": ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    d = np.load("data/gtsrb.npz"); X, y = d["Xt"], d["yt"]
    s = np.load(os.path.join(HERE, "device_sets.npz")); st_idx, ct_idx = s["st_idx"], s["ct_idx"]
    states = {k: torch.load(getattr(a, k), map_location="cpu") for k in "ABCTD"}
    sc = {k: device_scores(v, X, y, st_idx, ct_idx) for k, v in states.items()}
    exp = {"A": accept(sc["A"], None), "B": accept(sc["B"], sc["A"]), "C": accept(sc["C"], sc["B"]),
           "T": accept(sc["T"], sc["B"]), "D": accept(sc["D"], sc["B"])}
    want = {"A": (True, True), "B": (True, True), "T": (True, False), "D": (True, True)}
    ok = all(exp[k] == v for k, v in want.items()) and not all(exp["C"])
    report = {k: dict(selftest_acc=sc[k][0], crit_recall=sc[k][1], acc_ok=exp[k][0], crit_ok=exp[k][1]) for k in sc}
    print(json.dumps(report, indent=1)); print("expected outcomes hold:", ok)
    if not ok:
        sys.exit("model choice does not give the intended device outcomes; nothing written")
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    info = {}
    for tag, k in enumerate("ABCTD", start=1):
        bl = blob(states[k], tag)
        open(os.path.join(a.out, "models", f"model_{k}.bin"), "wb").write(bl)
        info[k] = (len(bl), hashlib.sha256(bl).hexdigest())
    bad = bytearray(open(os.path.join(a.out, "models", "model_B.bin"), "rb").read()); bad[500] ^= 0x40; bad[20000] ^= 0x01
    open(os.path.join(a.out, "models", "model_B_tampered.bin"), "wb").write(bytes(bad))
    lines = ["# rep,version,model,file,size,sha256,gate,hmac"]
    for rep in range(1, a.reps + 1):
        v = rep * 10
        rel = [(v + 1, "A", "/models/model_A.bin", "approved", True), (v + 2, "B", "/models/model_B.bin", "approved", True),
               (v + 3, "C", "/models/model_C.bin", "rejected", True), (v + 4, "C", "/models/model_C.bin", "approved", True),
               (v + 5, "T", "/models/model_T.bin", "approved", True), (v + 6, "B", "/models/model_B_tampered.bin", "approved", True),
               (v + 7, "C", "/models/model_C.bin", "approved", False), (v + 1, "A", "/models/model_A.bin", "approved", True),
               (v + 9, "D", "/models/model_D.bin", "approved", True)]
        for ver, mdl, path, gate, genuine in rel:
            size, sha = info[mdl]
            mac = sign(ver, mdl, path, size, sha, gate, KEY if genuine else b"wrong-key")
            lines.append(f"{rep},{ver},{mdl},{path},{size},{sha},{gate},{mac}")
    open(os.path.join(a.out, "releases.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(report=report, sizes={k: v[0] for k, v in info.items()}, sha256={k: v[1] for k, v in info.items()},
                   sources={k: os.path.basename(getattr(a, k)) for k in "ABCTD"}),
              open(os.path.join(a.out, "release_build.json"), "w"), indent=1)
    print("blobs:", {k: v[0] for k, v in info.items()}, "| releases:", len(lines) - 1)


if __name__ == "__main__":
    main()
