"""Prepare both datasets in one format for fl2.py.
GTSRB: track-level split (gate set V = 10% of tracks, OEM = 15%, fleet = rest), test set T = official test set.
ITSC (Indian traffic signs): exact and near-identical images (RMS <= 5 grey levels at 32x32) are merged into one,
groups whose copies carry different labels are dropped, and unique images are split by class into
fleet 40%, OEM 15%, V 20%, T 25%. A fixed 25% of fleet and OEM images become night-time captures.
CIFAR-10: test batch (grayscale) gives the OOD sets for V and T; vehicle classes of the training batches give the
false-positive pool used by one fault type."""
import os, sys, tarfile, pickle, json
import numpy as np, torch

C = "raw"; OUT = "data"
rng = np.random.default_rng(0)

def gray(rgb):  # ITU-R BT.601 luma, as PIL "L"
    r, g, b = rgb[:, 0].astype(np.float32), rgb[:, 1].astype(np.float32), rgb[:, 2].astype(np.float32)
    return np.floor((r * 299 + g * 587 + b * 114) / 1000 + 0.5).clip(0, 255).astype(np.uint8)

def night_flags(n):
    f = np.zeros(n, bool); f[rng.choice(n, int(round(0.25 * n)), replace=False)] = True; return f

# ---------- CIFAR ----------
tf = tarfile.open(os.path.join(C, "cifar-10-python.tar.gz"))
def batch(name):
    d = pickle.load(tf.extractfile(f"cifar-10-batches-py/{name}"), encoding="bytes")
    return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])
Xc_te, _ = batch("test_batch")
ood = np.load(os.path.join(C, "cifar_ood32.npz"))["X"]
match = float((gray(Xc_te) == ood).mean())
fp = []
for i in range(1, 6):
    Xb, yb = batch(f"data_batch_{i}"); fp.append(gray(Xb[np.isin(yb, [0, 1, 8, 9])]))
fp = np.concatenate(fp)
np.savez_compressed(os.path.join(OUT, "cifar.npz"), ood_v=ood[:5000], ood_t=ood[5000:], fp_pool=fp)

# ---------- GTSRB ----------
d = np.load(os.path.join(C, "gtsrb32.npz"))
Xtr, ytr, trk = d["Xtr"], d["ytr"], d["trk"]
r0 = np.random.default_rng(0)                      # same track split as the first study (split_seed 0)
val_t, oem_t = [], []
for c in range(43):
    t = np.unique(trk[ytr == c]); r0.shuffle(t)
    nv = max(1, int(round(0.10 * len(t)))); no = max(1, int(round(0.15 * len(t))))
    val_t.extend(t[:nv]); oem_t.extend(t[nv:nv + no])
iv, io_ = np.isin(trk, val_t), np.isin(trk, oem_t); ifl = ~(iv | io_)
np.savez_compressed(os.path.join(OUT, "gtsrb.npz"), Xf=Xtr[ifl], yf=ytr[ifl], gf=trk[ifl], nf=night_flags(int(ifl.sum())),
                    Xo=Xtr[io_], yo=ytr[io_], no=night_flags(int(io_.sum())), Xv=Xtr[iv], yv=ytr[iv], Xt=d["Xte"], yt=d["yte"],
                    classes=np.array([str(i) for i in range(43)]))
g_info = dict(fleet=int(ifl.sum()), oem=int(io_.sum()), V=int(iv.sum()), T=int(len(d["yte"])), V_tracks=len(val_t))

# ---------- ITSC ----------
d = np.load(os.path.join(OUT, "itsc32.npz")); cls = list(d["classes"])
X = np.concatenate([d["Xtr"], d["Xte"]]); y = np.concatenate([d["ytr"], d["yte"]])
F = torch.from_numpy(X.reshape(len(X), -1).astype(np.float32)); D = torch.cdist(F, F) / 32.0
parent = np.arange(len(X))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
ii, jj = torch.nonzero(torch.triu(D <= 5.0, diagonal=1), as_tuple=True)
for a, b in zip(ii.tolist(), jj.tolist()):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra
grp = np.array([find(i) for i in range(len(X))])
keep = []
dropped_groups = 0
for gid in np.unique(grp):
    m = np.where(grp == gid)[0]
    if len(set(y[m])) > 1: dropped_groups += 1; continue
    keep.append(m[0])                                   # one image per group
keep = np.array(sorted(keep)); Xu, yu = X[keep], y[keep]
split = np.empty(len(yu), dtype="<U5")
for c in range(len(cls)):
    m = np.where(yu == c)[0]; rng.shuffle(m); n = len(m)
    nv, nt, no = int(round(0.20 * n)), int(round(0.25 * n)), int(round(0.15 * n))
    if n >= 4: nv, nt = max(nv, 1), max(nt, 1)
    split[m[:nv]] = "V"; split[m[nv:nv + nt]] = "T"; split[m[nv + nt:nv + nt + no]] = "O"; split[m[nv + nt + no:]] = "F"
f, o = split == "F", split == "O"
np.savez_compressed(os.path.join(OUT, "itsc.npz"), Xf=Xu[f], yf=yu[f], gf=np.arange(int(f.sum())), nf=night_flags(int(f.sum())),
                    Xo=Xu[o], yo=yu[o], no=night_flags(int(o.sum())), Xv=Xu[split == "V"], yv=yu[split == "V"],
                    Xt=Xu[split == "T"], yt=yu[split == "T"], classes=np.array(cls))
i_info = dict(images_in_archive=int(len(X)), near_duplicate_groups=int(len(np.unique(grp))), label_conflict_groups_dropped=dropped_groups,
              unique_images=int(len(yu)), fleet=int(f.sum()), oem=int(o.sum()), V=int((split == "V").sum()), T=int((split == "T").sum()))
info = dict(cifar_gray_matches_earlier_ood_file=match, fp_pool=int(len(fp)), gtsrb=g_info, itsc=i_info)
json.dump(info, open(os.path.join(OUT, "prep_info.json"), "w"), indent=1); print(json.dumps(info))
