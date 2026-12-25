"""Embed 60 GTSRB test images of the five safety-critical classes (12 per class) for the on-device acceptance test.
Images already used by the 100-image self-test are excluded. numpy default_rng(8)."""
import re, numpy as np
d = np.load("data/gtsrb.npz"); Xt, yt = d["Xt"], d["yt"]
src = open("esp32/SafetyGatedOTA_v2/selftest_data.h").read()
rows = re.findall(r"\{([0-9,]+)\}", src.split("ST_IMG")[1])
st = np.array([[int(v) for v in r.split(",")] for r in rows], dtype=np.uint8); assert st.shape == (100, 1024)
flat = Xt.reshape(len(Xt), -1)
st_idx = [int(np.where((flat == s).all(1))[0][0]) for s in st]
rng = np.random.default_rng(8); CRIT = [13, 14, 17, 27, 28]; pick = []
for c in CRIT:
    pool = np.setdiff1d(np.where(yt == c)[0], st_idx); pick += sorted(rng.choice(pool, 12, replace=False).tolist())
pick = np.array(pick)
with open("esp32/SafetyGatedOTA_v2/crit_data.h", "w") as f:
    f.write("#pragma once\n/* 60 GTSRB test images (32x32 grayscale) of the safety-critical classes 13, 14, 17, 27, 28 (12 each),\n"
            "   disjoint from the 100 self-test images; numpy default_rng(8) */\n#define CT_N 60\n")
    f.write("static const uint8_t CT_LBL[CT_N] = {" + ",".join(str(int(v)) for v in yt[pick]) + "};\n")
    f.write("static const uint8_t CT_IMG[CT_N][1024] = {\n" + ",\n".join("{" + ",".join(str(int(v)) for v in flat[i]) + "}" for i in pick) + "\n};\n")
np.savez("esp32/device_sets.npz", st_idx=np.array(st_idx), ct_idx=pick)
print("self-test indices found:", len(st_idx), "| critical set:", len(pick), np.bincount(yt[pick], minlength=43)[CRIT])
