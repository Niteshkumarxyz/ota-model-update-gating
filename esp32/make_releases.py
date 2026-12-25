"""Build int8 model blobs and the signed release list for the ESP32 experiment.

usage: python make_releases.py --A modelA.pt --B modelB.pt --C modelC.pt --out ../server/www [--reps 5]
Model blob: "FLM1" | uint32 tag | uint32 payload | per layer: int8 w | float32 scale | float32 bias
Per repetition the release list holds six releases (versions rep*10+1 .. rep*10+6):
  1 model A, gate approved          -> first install
  2 model B, gate approved          -> normal update
  3 model C, gate rejected          -> device must skip
  4 model C, marked approved        -> 'escaped' faulty model, on-device self-test must roll it back
  5 model B, tampered file          -> SHA-256 mismatch, device must reject
  6 model C, forged metadata        -> HMAC check fails, device must reject
"""
import argparse, hashlib, hmac, os, struct
import numpy as np, torch

KEY = b"sg-demo-key-2026-not-for-production"   # must equal HMAC_KEY in config.h
LAYERS = [("c1", 16, 9), ("c2", 32, 16 * 9), ("c3", 32, 32 * 9), ("f1", 32, 512), ("f2", 43, 32)]


def quantize(state):
    """Per-output-channel symmetric int8 weights; returns {layer: (q int8 [out, fan_in], scale f32 [out], bias f32 [out])}."""
    out = {}
    for name, n_out, fan_in in LAYERS:
        w = state[f"{name}.weight"].detach().float().numpy().reshape(n_out, fan_in)
        b = state[f"{name}.bias"].detach().float().numpy().astype(np.float32)
        s = np.abs(w).max(axis=1) / 127.0
        s[s == 0] = 1.0
        q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
        out[name] = (q, s.astype(np.float32), b)
    return out


def blob(state, tag):
    qz = quantize(state)
    payload = b"".join(qz[n][0].tobytes() + qz[n][1].astype("<f4").tobytes() + qz[n][2].astype("<f4").tobytes() for n, _, _ in LAYERS)
    return b"FLM1" + struct.pack("<II", tag, len(payload)) + payload


def dequantized_state(state):
    """State dict with weights replaced by q*scale (what the C engine computes)."""
    qz = quantize(state); st = {k: v.clone() for k, v in state.items()}
    for name, n_out, fan_in in LAYERS:
        q, s, _ = qz[name]
        st[f"{name}.weight"] = torch.from_numpy((q.astype(np.float32) * s[:, None]).reshape(state[f"{name}.weight"].shape))
    return st


def sign(version, model, path, size, sha, gate, key=KEY):
    msg = f"{version}|{model}|{path}|{size}|{sha}|{gate}".encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True); ap.add_argument("--B", required=True); ap.add_argument("--C", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    info = {}
    for tag, key in ((1, "A"), (2, "B"), (3, "C")):
        st = torch.load(getattr(a, key), map_location="cpu")
        bl = blob(st, tag)
        with open(os.path.join(a.out, "models", f"model_{key}.bin"), "wb") as f:
            f.write(bl)
        info[key] = (len(bl), hashlib.sha256(bl).hexdigest())
    good_b = open(os.path.join(a.out, "models", "model_B.bin"), "rb").read()
    bad = bytearray(good_b); bad[500] ^= 0x40; bad[20000] ^= 0x01        # two flipped bits in the weights
    with open(os.path.join(a.out, "models", "model_B_tampered.bin"), "wb") as f:
        f.write(bytes(bad))
    lines = ["# rep,version,model,file,size,sha256,gate,hmac"]
    for rep in range(1, a.reps + 1):
        v = rep * 10
        rel = [(v + 1, "A", "/models/model_A.bin", "approved", True),
               (v + 2, "B", "/models/model_B.bin", "approved", True),
               (v + 3, "C", "/models/model_C.bin", "rejected", True),
               (v + 4, "C", "/models/model_C.bin", "approved", True),
               (v + 5, "B", "/models/model_B_tampered.bin", "approved", True),
               (v + 6, "C", "/models/model_C.bin", "approved", False)]
        for ver, mdl, path, gate, genuine in rel:
            size, sha = info[mdl]
            mac = sign(ver, mdl, path, size, sha, gate, KEY if genuine else b"wrong-key")
            lines.append(f"{rep},{ver},{mdl},{path},{size},{sha},{gate},{mac}")
    with open(os.path.join(a.out, "releases.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("blobs:", {k: v[0] for k, v in info.items()}, "| releases:", len(lines) - 1)


if __name__ == "__main__":
    main()
