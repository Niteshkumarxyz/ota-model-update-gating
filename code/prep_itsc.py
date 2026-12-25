"""Build a 32x32 grayscale array file from the Indian Traffic Sign Classification archive (CC BY 4.0).
Keeps the archive's own train/test split; reports exact-duplicate images across the split by 8x8 average hash."""
import zipfile, io, json, sys, collections
import numpy as np
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(src)
names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg"))
classes = sorted({n.split("/")[2] for n in names})
cid = {c: i for i, c in enumerate(classes)}
X = {"train": [], "test": []}; y = {"train": [], "test": []}; h = {"train": [], "test": []}
for n in names:
    split, c = n.split("/")[1], n.split("/")[2]
    im = Image.open(io.BytesIO(z.read(n))).convert("L")
    a = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.uint8)
    X[split].append(a); y[split].append(cid[c])
    s = np.asarray(im.resize((8, 8), Image.BOX), dtype=np.float32); h[split].append(((s > s.mean()).astype(np.uint8)).tobytes())
train_h = collections.Counter(h["train"])
dup = sum(1 for k in h["test"] if k in train_h)
np.savez_compressed(out, Xtr=np.stack(X["train"]), ytr=np.array(y["train"]), Xte=np.stack(X["test"]), yte=np.array(y["test"]),
                    classes=np.array(classes))
info = dict(n_train=len(y["train"]), n_test=len(y["test"]), n_classes=len(classes),
            test_images_with_identical_train_hash=dup, test_share_identical_hash=round(dup / len(y["test"]), 4))
print(json.dumps(info))
json.dump(info, open(out.replace(".npz", "_info.json"), "w"), indent=1)
