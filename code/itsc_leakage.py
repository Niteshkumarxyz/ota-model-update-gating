"""Train/test overlap in the official split of dataset B: minimum RMS grey-level distance (32x32) from each test image
to any training image."""
import json, numpy as np, torch
d = np.load("data/itsc32.npz")
tr = torch.from_numpy(d["Xtr"].reshape(len(d["Xtr"]), -1).astype(np.float32))
te = torch.from_numpy(d["Xte"].reshape(len(d["Xte"]), -1).astype(np.float32))
dmin, arg = (torch.cdist(te, tr) / 32.0).min(1)
same_label = (d["ytr"][arg.numpy()] == d["yte"])
out = dict(n_test=int(len(te)), n_train=int(len(tr)),
           identical_rms_le_0_5=int((dmin <= 0.5).sum()), share_identical=round(float((dmin <= 0.5).float().mean()), 4),
           near_rms_le_5=int((dmin <= 5).sum()), share_near=round(float((dmin <= 5).float().mean()), 4),
           identical_with_other_label=int(((dmin <= 0.5).numpy() & ~same_label).sum()))
print(json.dumps(out)); json.dump(out, open("data/itsc_leakage.json", "w"), indent=1)
