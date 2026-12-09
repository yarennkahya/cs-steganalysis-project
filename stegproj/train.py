"""
SRM-residual CNN steganalysis: training + evaluation + robustness.

Pipeline
  image (uint8 gray) -> 30 SRM-style high-pass filters (5x5) -> truncation (TLU, T=3)
  -> small ResNet-style CNN -> cover / stego

Data layout (created by prepare.py and embed.py)
  <data>/cover/*.png
  <data>/stego/<scheme>_<payload>/*.png      (same file names as the covers)

Image-level splits (70/15/15): a cover and ALL of its stego versions always go
to the same part, so no cover/stego twin can leak between train and test.
The experiment is repeated for several seeds (= several different splits) and
mean +- std is reported.

Evaluation conditions on the test split
  clean | jpeg75 | jpeg95 | noise1 | noise2   (same transform applied to cover and stego)
  cross:<name>  (cover-source mismatch: another dataset folder with the same layout)

Usage
  python train.py --data data --stego suniward_0.4 --epochs 30 --seeds 0 1 2 --out runs/suniward04
  python train.py --data data --stego suniward_0.4 hill_0.4 wow_0.4 --out runs/adaptive
"""
import argparse
import io
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score


# ----------------------------------------------------------------------------
# SRM-style filter bank (30 filters)
# ----------------------------------------------------------------------------
def srm_bank():
    k5 = lambda: np.zeros((5, 5), dtype=np.float32)
    bank = []
    dirs8 = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    # first order (8)
    for dy, dx in dirs8:
        k = k5(); k[2, 2] = -1; k[2 + dy, 2 + dx] = 1; bank.append(k)
    # second order (4)
    for dy, dx in dirs8[:4]:
        k = k5(); k[2, 2] = -2; k[2 + dy, 2 + dx] = 1; k[2 - dy, 2 - dx] = 1; bank.append(k)
    # third order (8)
    for dy, dx in dirs8:
        k = k5()
        for step, c in zip((-1, 0, 1, 2), (-1, 3, -3, 1)):
            k[2 + step * dy, 2 + step * dx] = c
        bank.append(k)
    # SQUARE 3x3 (1)
    k = k5(); k[1:4, 1:4] = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4.0; bank.append(k)
    # EDGE 3x3 (4)
    e3 = np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]], dtype=np.float32) / 2.0
    for r in range(4):
        k = k5(); k[1:4, 1:4] = np.rot90(e3, r); bank.append(k)
    # SQUARE 5x5 (1)
    s5 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=np.float32) / 12.0
    bank.append(s5.copy())
    # EDGE 5x5 (4)
    e5 = s5.copy(); e5[3:, :] = 0
    for r in range(4):
        bank.append(np.rot90(e5, r).copy())
    assert len(bank) == 30
    return np.stack(bank)


class SRMLayer(nn.Module):
    def __init__(self, T=3.0, trainable=False):
        super().__init__()
        w = torch.tensor(srm_bank()).unsqueeze(1)
        self.weight = nn.Parameter(w, requires_grad=trainable)
        self.T = T

    def forward(self, x):
        return torch.clamp(F.conv2d(x, self.weight, padding=2), -self.T, self.T)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, pool=False):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.pool = nn.AvgPool2d(2) if pool else nn.Identity()

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        y = F.relu(y + (x if self.sc is None else self.sc(x)))
        return self.pool(y)


class SRMResNet(nn.Module):
    def __init__(self, width=32, trainable_srm=False):
        super().__init__()
        self.srm = SRMLayer(trainable=trainable_srm)
        self.stem = nn.Sequential(nn.Conv2d(30, width, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        self.body = nn.Sequential(
            ResBlock(width, width, pool=True),
            ResBlock(width, 2 * width, pool=True),
            ResBlock(2 * width, 4 * width, pool=True),
            ResBlock(4 * width, 4 * width),
        )
        self.fc = nn.Linear(4 * width, 2)

    def forward(self, x):
        x = self.body(self.stem(self.srm(x)))
        return self.fc(x.mean(dim=(2, 3)))


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def load_folder(folder, names):
    return np.stack([np.array(Image.open(os.path.join(folder, n)).convert("L")) for n in names])


def load_dataset(root, stego_names):
    cdir = os.path.join(root, "cover")
    names = sorted(f for f in os.listdir(cdir) if f.endswith(".png"))
    cover = load_folder(cdir, names)
    stego = {s: load_folder(os.path.join(root, "stego", s), names) for s in stego_names}
    return names, cover, stego


def split_ids(n, seed):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    return p[:a], p[a:b], p[b:]


def jpeg(img, qf):
    buf = io.BytesIO()
    Image.fromarray(img, "L").save(buf, "JPEG", quality=qf)
    return np.array(Image.open(buf).convert("L"))


def apply_condition(arr, cond, rng):
    if cond == "clean":
        return arr
    if cond.startswith("jpeg"):
        qf = int(cond[4:])
        return np.stack([jpeg(a, qf) for a in arr])
    if cond.startswith("noise"):
        sigma = float(cond[5:])
        n = np.round(rng.normal(0, sigma, arr.shape))
        return np.clip(arr.astype(np.int16) + n, 0, 255).astype(np.uint8)
    raise ValueError(cond)


def augment(batch, rng):
    k = int(rng.integers(4))
    batch = np.rot90(batch, k, axes=(1, 2))
    if rng.random() < 0.5:
        batch = batch[:, :, ::-1]
    return np.ascontiguousarray(batch)


def robust_aug(batch, half, rng, p):
    """With probability p per pair, apply the same random distortion to cover and stego
    (JPEG with QF in [70, 98] or Gaussian noise with sigma in [0.5, 2.5])."""
    out = batch.copy()
    for i in range(half):
        if rng.random() >= p:
            continue
        if rng.random() < 0.5:
            qf = int(rng.integers(70, 99))
            out[i], out[half + i] = jpeg(out[i], qf), jpeg(out[half + i], qf)
        else:
            sigma = float(rng.uniform(0.5, 2.5))
            for j in (i, half + i):
                n = np.round(rng.normal(0, sigma, out[j].shape))
                out[j] = np.clip(out[j].astype(np.int16) + n, 0, 255).astype(np.uint8)
    return out


@torch.no_grad()
def predict(model, arr, device, bs=64):
    model.eval()
    out = []
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(arr[i:i + bs]).float().unsqueeze(1).to(device)
        out.append(F.softmax(model(x), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def metrics(p_cover, p_stego, thr5=None):
    tn = (p_cover <= 0.5).sum(); fp = (p_cover > 0.5).sum()
    tp = (p_stego > 0.5).sum(); fn = (p_stego <= 0.5).sum()
    y = np.r_[np.zeros(len(p_cover)), np.ones(len(p_stego))]
    s = np.r_[p_cover, p_stego]
    d = dict(accuracy=float((tp + tn) / len(y)), fpr=float(fp / max(fp + tn, 1)),
             fnr=float(fn / max(fn + tp, 1)), auc=float(roc_auc_score(y, s)))
    if thr5 is not None:  # threshold fixed on the validation covers for a 5% target FPR
        d.update(fpr_c=float((p_cover > thr5).mean()), tpr_c=float((p_stego > thr5).mean()),
                 acc_c=float(0.5 * ((p_cover <= thr5).mean() + (p_stego > thr5).mean())))
    return d


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
def run_seed(seed, cover, stego, stego_names, a, device, cross):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va, te = split_ids(len(cover), seed)
    model = SRMResNet(width=a.width, trainable_srm=a.train_srm).to(device)
    if a.init:
        model.load_state_dict(torch.load(os.path.join(a.init, f"model_seed{seed}.pt"), map_location="cpu"))
        print(f"[seed {seed}] initialised from {a.init}", flush=True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    half = a.batch // 2
    best_val, best_state = -1.0, None
    t0 = time.time()
    if a.eval_only:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(1, (0 if a.eval_only else a.epochs) + 1):
        model.train()
        perm = rng.permutation(tr)
        tot, n = 0.0, 0
        for i in range(0, len(perm) - half + 1, half):
            ids = perm[i:i + half]
            chosen = [stego_names[j] for j in rng.integers(len(stego_names), size=len(ids))]
            st = np.stack([stego[c][k] for c, k in zip(chosen, ids)])
            batch = augment(np.concatenate([cover[ids], st]), rng)  # same transform for the pair
            if a.robust > 0:
                batch = robust_aug(batch, len(ids), rng, a.robust)
            y = torch.cat([torch.zeros(len(ids)), torch.ones(len(ids))]).long().to(device)
            x = torch.from_numpy(batch).float().unsqueeze(1).to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        pc = predict(model, cover[va], device)
        vacc = np.mean([metrics(pc, predict(model, stego[s][va], device))["accuracy"] for s in stego_names])
        if vacc > best_val:
            best_val = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[seed {seed}] epoch {ep:3d}/{a.epochs}  loss {tot / max(n, 1):.4f}  val acc {vacc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    if not a.eval_only:
        torch.save(best_state, os.path.join(a.out, f"model_seed{seed}.pt"))
    # decision threshold for a 5% false-positive rate, chosen on clean validation covers
    thr5 = float(np.quantile(predict(model, cover[va], device), 0.95))

    rows = []
    erng = np.random.default_rng(1234 + seed)
    for cond in a.conditions:
        cov_t = apply_condition(cover[te], cond, erng)
        pc = predict(model, cov_t, device)
        for s in a.eval_stego or stego_names:
            if s not in stego:
                continue
            ps = predict(model, apply_condition(stego[s][te], cond, erng), device)
            rows.append(dict(seed=seed, condition=cond, stego=s, **metrics(pc, ps, thr5)))
    for name, (c_arr, s_dict) in cross.items():
        pc = predict(model, c_arr, device)
        for s in a.eval_stego or stego_names:
            if s in s_dict:
                rows.append(dict(seed=seed, condition=f"cross:{name}", stego=s,
                                 **metrics(pc, predict(model, s_dict[s], device), thr5)))
    return rows


def summarize(rows):
    keys = sorted({(r["condition"], r["stego"]) for r in rows})
    ms = ["accuracy", "fpr", "auc", "fpr_c", "tpr_c"]
    lines = ["condition,stego,n_seeds," + ",".join(f"{m}_mean,{m}_std" for m in ms)]
    for cond, s in keys:
        r = [x for x in rows if x["condition"] == cond and x["stego"] == s]
        f = lambda k: (np.mean([x[k] for x in r]), np.std([x[k] for x in r]))
        lines.append(f"{cond},{s},{len(r)}," + ",".join("{:.4f},{:.4f}".format(*f(m)) for m in ms))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stego", nargs="+", required=True, help="stego folder names used for training")
    ap.add_argument("--eval_stego", nargs="+", default=None, help="stego folders to evaluate on (default: same)")
    ap.add_argument("--cross", nargs="*", default=[], help="other dataset roots for cover-source-mismatch tests")
    ap.add_argument("--conditions", nargs="+", default=["clean", "jpeg95", "jpeg75", "noise1", "noise2"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--train_srm", action="store_true", help="make SRM filters trainable (default: fixed)")
    ap.add_argument("--save_model", action="store_true", help="(kept for compatibility; models are always saved)")
    ap.add_argument("--init", default=None, help="folder with model_seed<k>.pt to start from (fine-tuning)")
    ap.add_argument("--eval_only", action="store_true", help="no training, only evaluate the --init models")
    ap.add_argument("--robust", type=float, default=0.0, help="probability of JPEG/noise augmentation per pair")
    ap.add_argument("--out", default="runs/exp")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    device = pick_device()
    print("device:", device)
    all_stego = sorted(set(a.stego) | set(a.eval_stego or []))
    names, cover, stego = load_dataset(a.data, all_stego)
    print(f"{len(cover)} covers, {cover.shape[1:]}, stego sets: {list(stego)}")
    cross = {}
    for root in a.cross:
        _, c2, s2 = load_dataset(root, all_stego)
        cross[os.path.basename(os.path.normpath(root))] = (c2, s2)

    rows = []
    for seed in a.seeds:
        rows += run_seed(seed, cover, stego, a.stego, a, device, cross)
        with open(os.path.join(a.out, "results.json"), "w") as f:
            json.dump(rows, f, indent=1)
        with open(os.path.join(a.out, "summary.csv"), "w") as f:
            f.write(summarize(rows))
    print("\n" + summarize(rows))


if __name__ == "__main__":
    main()
