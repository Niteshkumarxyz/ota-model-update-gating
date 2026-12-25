"""ITSC split: merge exact/near-identical images (RMS <= 5 grey levels at 32x32), drop groups with conflicting labels,
keep classes with >= 20 unique images, split unique images by class: fleet 40%, OEM 15%, V 20%, T 25%;
25% of fleet and OEM images become night-time captures (fixed draw)."""
import os, json
import numpy as np, torch
OUT = "data"
rng = np.random.default_rng(0)
def night_flags(n):
    f = np.zeros(n, bool); f[rng.choice(n, int(round(0.25 * n)), replace=False)] = True; return f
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
cnt = np.bincount(yu, minlength=len(cls)); kept_cls = [c for c in range(len(cls)) if cnt[c] >= 20]
sel = np.isin(yu, kept_cls); remap = {c: i for i, c in enumerate(kept_cls)}
Xu, yu = Xu[sel], np.array([remap[c] for c in yu[sel]]); cls = [cls[c] for c in kept_cls]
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
              unique_images_in_kept_classes=int(len(yu)), classes_kept=len(cls), min_unique_images_per_class=20, fleet=int(f.sum()), oem=int(o.sum()), V=int((split == "V").sum()), T=int((split == "T").sum()))
json.dump(i_info, open(os.path.join(OUT, "itsc_split_info.json"), "w"), indent=1); print(json.dumps(i_info))
