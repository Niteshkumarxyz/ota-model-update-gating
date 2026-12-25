"""Convert the official archives in raw/ into the 32x32 grey-scale source arrays read by prep_data.py:
raw/gtsrb32.npz  (GTSRB training images with track ids, official test set; signs cropped to their ROI)
raw/cifar_ood32.npz  (CIFAR-10 test batch in grey scale; first 5,000 images form the gate OOD set, the rest the test OOD set)"""
import os, io, csv, zipfile, tarfile, pickle
import numpy as np
from PIL import Image

D = "raw"


def prep(img_bytes, roi):
    im = Image.open(io.BytesIO(img_bytes))
    x1, y1, x2, y2 = roi
    im = im.crop((x1, y1, x2 + 1, y2 + 1)).convert("L").resize((32, 32), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


Xtr, ytr, trk = [], [], []
with zipfile.ZipFile(os.path.join(D, "GTSRB_Final_Training_Images.zip")) as z:
    for c in sorted(n for n in z.namelist() if n.endswith(".csv")):
        folder = c.rsplit("/", 1)[0]
        for r in csv.DictReader(io.TextIOWrapper(z.open(c), encoding="utf-8"), delimiter=";"):
            roi = tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
            Xtr.append(prep(z.read(f"{folder}/{r['Filename']}"), roi))
            cls = int(r["ClassId"]); ytr.append(cls); trk.append(cls * 1000 + int(r["Filename"].split("_")[0]))
with zipfile.ZipFile(os.path.join(D, "GTSRB_Final_Test_GT.zip")) as z:
    gt_name = [n for n in z.namelist() if n.endswith(".csv")][0]
    gt = {r["Filename"]: r for r in csv.DictReader(io.TextIOWrapper(z.open(gt_name), encoding="utf-8"), delimiter=";")}
Xte, yte = [], []
with zipfile.ZipFile(os.path.join(D, "GTSRB_Final_Test_Images.zip")) as z:
    for n in sorted(n for n in z.namelist() if n.endswith(".ppm")):
        r = gt[n.rsplit("/", 1)[1]]
        roi = tuple(int(r[k]) for k in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"))
        Xte.append(prep(z.read(n), roi)); yte.append(int(r["ClassId"]))
np.savez_compressed(os.path.join(D, "gtsrb32.npz"), Xtr=np.stack(Xtr), ytr=np.array(ytr, np.int64), trk=np.array(trk, np.int64),
                    Xte=np.stack(Xte), yte=np.array(yte, np.int64))

with tarfile.open(os.path.join(D, "cifar-10-python.tar.gz"), "r:gz") as t:
    b = pickle.load(t.extractfile(t.getmember("cifar-10-batches-py/test_batch")), encoding="bytes")
x = b[b"data"].reshape(-1, 3, 32, 32).astype(np.float32)
gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).round().clip(0, 255).astype(np.uint8)
np.savez_compressed(os.path.join(D, "cifar_ood32.npz"), X=gray)
print("gtsrb train", len(ytr), "test", len(yte), "| cifar test", len(gray))
