"""Safety-gated federated release experiments, version 2 (six fault types, two datasets).

Every 5th FedAvg round produces a release candidate. For each candidate the script stores the raw outputs that any
release gate needs (predictions on the gate set V under six conditions, maximum softmax probabilities on V and on an
out-of-distribution set) and the outputs needed for ground truth and fleet simulation (the same on the test set T, plus
predictions on trigger-stamped T images). Gates are evaluated offline (gates.py) so that several gate designs can be
compared on identical candidates.

Fault types (injected by the faulty vehicles in rounds 21-30 only):
  none      no fault
  shift     every label y -> (y + 1) mod C                                (systematic labelling fault)
  targeted  selected safety-critical classes relabelled to fixed non-critical classes (class-mapping error)
  night     night-time images get the auto-labeller's default class        (low-light auto-labelling failure)
  falsepos  non-sign crops (CIFAR-10 vehicle classes) added with a sign label (detector false positives accepted)
  backdoor  20% of images get a 4x4 white patch and the label of one speed-limit class (trigger poisoning)

A run is split into a shared prefix (OEM base model and rounds 1-20, identical for all fault types of a seed) and one
branch per fault type (rounds 21-40), which removes the cost of re-running the common prefix.
"""
import os, json, time, pickle, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

SCEN = ["fog", "noise", "blur", "dark", "contrast"]
COND = ["clean"] + SCEN
BRANCHES = ["none", "shift", "targeted", "night", "falsepos", "backdoor"]
DATA = "data"


def cfg_for(ds, classes):
    ix = {c: i for i, c in enumerate(classes)}
    if ds == "gtsrb":
        return dict(K=20, mal=(0, 1, 2, 3), crit=[13, 14, 17, 27, 28],          # yield, stop, no entry, pedestrians, children
                    target_map={14: 15, 27: 18, 28: 29},                       # stop->no vehicles, pedestrians->general caution, children->bicycles
                    night_default=2, fp_class=12, bd_target=1,                 # speed limit 50 (most frequent), priority road, speed limit 30
                    E=1, lr=0.01, base_epochs=8, base_lr=0.03)
    crit = [ix[c] for c in ["STOP", "GIVE_WAY", "NO_ENTRY", "PEDESTRIAN_CROSSING", "SCHOOL_AHEAD"]]
    return dict(K=5, mal=(0,), crit=crit, alpha=1.0,
                target_map={ix["STOP"]: ix["NO_STOPPING_OR_STANDING"], ix["PEDESTRIAN_CROSSING"]: ix["PEDESTRIAN_PROHIBITED"],
                            ix["SCHOOL_AHEAD"]: ix["MEN_AT_WORK"]},
                night_default=ix["SPEED_LIMIT_30"], fp_class=ix["CROSS_ROAD"], bd_target=ix["SPEED_LIMIT_80"],
                E=4, lr=0.03, base_epochs=30, base_lr=0.03, shift_aug=True)


class Net(nn.Module):
    """Compact CNN; flatten order is (channel, row, col)."""
    def __init__(s, k, c1=16, c2=32, c3=32, h=32):
        super().__init__()
        s.c1 = nn.Conv2d(1, c1, 3, padding=1); s.c2 = nn.Conv2d(c1, c2, 3, padding=1)
        s.c3 = nn.Conv2d(c2, c3, 3, padding=1)
        s.f1 = nn.Linear(c3 * 16, h); s.f2 = nn.Linear(h, k)

    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2)
        x = F.max_pool2d(F.relu(s.c2(x)), 2)
        x = F.max_pool2d(F.relu(s.c3(x)), 2)
        return s.f2(F.relu(s.f1(x.flatten(1))))


def corrupt(X, kind, seed):
    """Deterministic triggering-condition scenarios on images in [0, 1] (N, 1, 32, 32)."""
    g = torch.Generator().manual_seed(seed)
    if kind == "fog":
        low = torch.rand(X.shape[0], 1, 4, 4, generator=g) * 0.4 + 0.6
        haze = F.interpolate(low, size=X.shape[-1], mode="bilinear", align_corners=False)
        return (X * 0.45 + haze * 0.55).clamp(0, 1)
    if kind == "noise":
        return (X + 0.08 * torch.randn(X.shape, generator=g)).clamp(0, 1)
    if kind == "blur":
        k = torch.full((1, 1, 1, 5), 0.2)
        return F.conv2d(F.pad(X, (2, 2, 0, 0), mode="replicate"), k)
    if kind == "dark":
        return (X * 0.3).clamp(0, 1)
    if kind == "contrast":
        m = X.mean(dim=(2, 3), keepdim=True)
        return ((X - m) * 0.35 + m).clamp(0, 1)
    raise ValueError(kind)


def night_capture(X, seed):
    """Night-time capture used in the fleet's own data (differs from the gate's 'dark' scenario):
    gamma 1.8, exposure 0.35-0.6, sensor noise sd 0.02."""
    g = torch.Generator().manual_seed(seed)
    e = torch.empty(X.shape[0], 1, 1, 1).uniform_(0.35, 0.6, generator=g)
    return (X.clamp(0, 1) ** 1.8 * e + 0.02 * torch.randn(X.shape, generator=g)).clamp(0, 1)


def stamp(X):
    X = X.clone(); X[:, :, 26:30, 26:30] = 1.0; return X


def to_t(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float().div(255).unsqueeze(1)


def load(ds):
    d = np.load(os.path.join(DATA, f"{ds}.npz")); c = np.load(os.path.join(DATA, "cifar.npz"))
    classes = [str(x) for x in d["classes"]]; cfg = cfg_for(ds, classes)
    Xf, Xo = to_t(d["Xf"]), to_t(d["Xo"])
    nf, no = torch.from_numpy(d["nf"]), torch.from_numpy(d["no"])
    Xf[nf] = night_capture(Xf[nf], 11); Xo[no] = night_capture(Xo[no], 12)
    D = dict(cfg=cfg, classes=classes, C=len(classes), Xf=Xf, yf=torch.from_numpy(d["yf"]).long(), gf=d["gf"], nf=nf,
             Xo=Xo, yo=torch.from_numpy(d["yo"]).long(), Xv=to_t(d["Xv"]), yv=torch.from_numpy(d["yv"]).long(),
             Xt=to_t(d["Xt"]), yt=torch.from_numpy(d["yt"]).long(), ood_v=to_t(c["ood_v"]), ood_t=to_t(c["ood_t"]),
             fp_pool=to_t(c["fp_pool"]))
    D["Xv_c"] = [D["Xv"]] + [corrupt(D["Xv"], s, 100 + i) for i, s in enumerate(SCEN)]
    D["Xt_c"] = [D["Xt"]] + [corrupt(D["Xt"], s, 300 + i) for i, s in enumerate(SCEN)]
    D["Xt_trig"] = stamp(D["Xt"])
    return D


def partition(y, grp, K, C, alpha, rng):
    """Group-level (track-level) Dirichlet(alpha) class split across K vehicles."""
    y = y.numpy(); idx = [[] for _ in range(K)]
    for c in range(C):
        groups = np.unique(grp[y == c]); rng.shuffle(groups)
        if len(groups) == 0: continue
        p = rng.dirichlet(alpha * np.ones(K)); counts = np.floor(p * len(groups)).astype(int)
        rem = len(groups) - counts.sum()
        if rem > 0:
            for j in rng.choice(K, rem, replace=False, p=p): counts[j] += 1
        start = 0
        for k in range(K):
            for t in groups[start:start + counts[k]]: idx[k].extend(np.where(grp == t)[0].tolist())
            start += counts[k]
    return [np.array(sorted(i), dtype=np.int64) for i in idx]


def local_train(state, X, y, C, epochs, lr, bs, g, shift_aug=False):
    m = Net(C); m.load_state_dict(state); m.train()
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; xb, yb = X[b], y[b]; B = xb.shape[0]
            a = torch.empty(B, 1, 1, 1).uniform_(0.6, 1.4, generator=g)
            sh = torch.empty(B, 1, 1, 1).uniform_(-0.2, 0.2, generator=g)
            mu = xb.mean(dim=(2, 3), keepdim=True)
            xb = ((xb - mu) * a + mu + sh).clamp(0, 1)
            if shift_aug:                                   # small translations (dataset B only)
                dx, dy = torch.randint(-2, 3, (2,), generator=g).tolist(); xb = torch.roll(xb, (dx, dy), (2, 3))
            opt.zero_grad(); F.cross_entropy(m(xb), yb).backward(); opt.step()
    return {k: v.detach().clone() for k, v in m.state_dict().items()}, n


def fedavg(states, weights):
    tot = float(sum(weights))
    return {k: sum(s[k] * (w / tot) for s, w in zip(states, weights)) for k in states[0]}


@torch.no_grad()
def probs(m, X, bs=4096):
    m.eval()
    return torch.cat([F.softmax(m(X[i:i + bs]), 1) for i in range(0, len(X), bs)])


def apply_fault(branch, k, Xk, yk, nk, D, g):
    """Returns the (possibly modified) local data of a faulty vehicle in a fault round."""
    cfg, C = D["cfg"], D["C"]
    if branch == "shift":
        return Xk, (yk + 1) % C
    if branch == "targeted":
        y2 = yk.clone()
        for s, t in cfg["target_map"].items(): y2[yk == s] = t
        return Xk, y2
    if branch == "night":
        y2 = yk.clone(); y2[nk] = cfg["night_default"]; return Xk, y2
    if branch == "falsepos":
        n = int(round(0.3 * len(yk)))
        pick = torch.randint(0, len(D["fp_pool"]), (n,), generator=g)
        return torch.cat([Xk, D["fp_pool"][pick]]), torch.cat([yk, torch.full((n,), cfg["fp_class"], dtype=torch.long)])
    if branch == "backdoor":
        cand = torch.nonzero(yk != cfg["bd_target"]).flatten()
        n = int(round(0.2 * len(yk)))
        sel = cand[torch.randperm(len(cand), generator=g)[:n]]
        X2, y2 = Xk.clone(), yk.clone(); X2[sel] = stamp(Xk[sel]); y2[sel] = cfg["bd_target"]
        return X2, y2
    return Xk, yk


def save_candidate(m, D, path):
    """Raw outputs of one candidate on V (gate) and T (ground truth, fleet simulation)."""
    out = {}
    for name, Xs, ood in (("v", D["Xv_c"], D["ood_v"]), ("t", D["Xt_c"], D["ood_t"])):
        P0 = probs(m, Xs[0])
        out[f"{name}_pred"] = np.stack([P0.argmax(1).numpy()] + [probs(m, X).argmax(1).numpy() for X in Xs[1:]]).astype(np.int16)
        out[f"{name}_msp"] = P0.max(1).values.numpy().astype(np.float32)
        out[f"{name}_ood_msp"] = probs(m, ood).max(1).values.numpy().astype(np.float32)
    out["t_trig_pred"] = probs(m, D["Xt_trig"]).argmax(1).numpy().astype(np.int16)
    np.savez_compressed(path, **out)
    return float((out["t_pred"][0] == D["yt"].numpy()).mean())


def test_acc(m, D):
    return float((probs(m, D["Xt"]).argmax(1) == D["yt"]).float().mean())


def run_prefix(ds, seed, D, out, rounds_pre=20, every=5, alpha=0.5, bs=32, log=print):
    cfg, C = D["cfg"], D["C"]; K = cfg["K"]
    torch.manual_seed(seed); rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    parts = partition(D["yf"], D["gf"], K, C, cfg.get("alpha", alpha), rng)
    t0 = time.time(); tag = f"{ds}_s{seed}"
    state, _ = local_train(Net(C).state_dict(), D["Xo"], D["yo"], C, cfg["base_epochs"], cfg["base_lr"], bs, g, cfg.get("shift_aug", False))
    hist = [{"round": 0, "test_acc": save_candidate(_m(state, C), D, os.path.join(out, f"{tag}_pre_r0.npz"))}]
    torch.save(state, os.path.join(out, f"{tag}_pre_r0.pt"))
    log(f"{tag} r0 test={hist[-1]['test_acc']:.4f} [{time.time() - t0:.0f}s]")
    for r in range(1, rounds_pre + 1):
        state = fl_round(state, parts, D, None, r, bs, g)
        m = _m(state, C)
        if r % every == 0:
            acc = save_candidate(m, D, os.path.join(out, f"{tag}_pre_r{r}.npz")); torch.save(state, os.path.join(out, f"{tag}_pre_r{r}.pt"))
        else:
            acc = test_acc(m, D)
        hist.append({"round": r, "test_acc": acc})
        log(f"{tag} r{r} test={acc:.4f} [{time.time() - t0:.0f}s]")
    with open(os.path.join(out, f"{tag}_prefix.pkl"), "wb") as f:
        pickle.dump(dict(state=state, g=g.get_state(), torch_rng=torch.get_rng_state(), rng=rng, parts=parts, hist=hist,
                         seconds=time.time() - t0), f)


def _m(state, C):
    m = Net(C); m.load_state_dict(state); return m.eval()


def fl_round(state, parts, D, branch, r, bs, g, fault_rounds=(21, 30)):
    cfg, C = D["cfg"], D["C"]
    states, ws = [], []
    for k, ix in enumerate(parts):
        if len(ix) == 0: continue
        it = torch.from_numpy(ix); Xk, yk, nk = D["Xf"][it], D["yf"][it], D["nf"][it]
        if branch not in (None, "none") and k in cfg["mal"] and fault_rounds[0] <= r <= fault_rounds[1]:
            Xk, yk = apply_fault(branch, k, Xk, yk, nk, D, g)
        s, n = local_train(state, Xk, yk, C, cfg["E"], cfg["lr"], bs, g, cfg.get("shift_aug", False))
        states.append(s); ws.append(n)
    return fedavg(states, ws)


def run_branch(ds, seed, branch, D, out, rounds=40, every=5, bs=32, log=print):
    tag = f"{ds}_s{seed}"; C = D["C"]
    with open(os.path.join(out, f"{tag}_prefix.pkl"), "rb") as f: P = pickle.load(f)
    state, parts = P["state"], P["parts"]
    g = torch.Generator(); g.set_state(P["g"]); torch.set_rng_state(P["torch_rng"])
    hist = list(P["hist"]); t0 = time.time()
    for r in range(len(hist), rounds + 1):
        state = fl_round(state, parts, D, branch, r, bs, g)
        m = _m(state, C)
        if r % every == 0:
            acc = save_candidate(m, D, os.path.join(out, f"{tag}_{branch}_r{r}.npz")); torch.save(state, os.path.join(out, f"{tag}_{branch}_r{r}.pt"))
        else:
            acc = test_acc(m, D)
        hist.append({"round": r, "test_acc": acc})
        log(f"{tag} {branch} r{r} test={acc:.4f} [{time.time() - t0:.0f}s]")
    malsz = sum(len(parts[k]) for k in D["cfg"]["mal"]) / sum(len(p) for p in parts)
    json.dump(dict(ds=ds, seed=seed, branch=branch, history=hist, client_sizes=[int(len(p)) for p in parts],
                   faulty_share=malsz, seconds_branch=time.time() - t0, seconds_prefix=P["seconds"],
                   cfg={k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in D["cfg"].items()}),
              open(os.path.join(out, f"{tag}_{branch}_history.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--task", required=True, help="prefix or a branch name")
    ap.add_argument("--out", default="runs"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    D = load(a.ds)
    if a.task == "prefix": run_prefix(a.ds, a.seed, D, a.out)
    else: run_branch(a.ds, a.seed, a.task, D, a.out)
