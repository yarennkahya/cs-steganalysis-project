"""
Classical LSB-replacement detectors used as baselines.

  chi-square attack (Westfeld & Pfitzmann, 1999)
      Compares the histogram counts of the value pairs (2k, 2k+1). LSB
      replacement with random bits equalises the two counts of every pair.
      Score = 1 - CDF_chi2(statistic): close to 1 means "pairs look equalised"
      i.e. likely stego.

  Sample Pair Analysis (Dumitrescu, Wu & Memon, 2002)
      Looks at adjacent pixel pairs (u, v), splits them into the sets
        X : v even & u<v, or v odd & u>v
        Y : v even & u>v, or v odd & u<v          (W is a subset of Y)
        Z : u == v
        W : u != v but floor(u/2) == floor(v/2)
      and assumes |X| = |Y| in a cover image. With relative message length p
      (each LSB flips with probability p/2) this gives the quadratic
        S*k^2 - 2*D*k + (W - Z) = 0 ,   k = 1 - p ,
      with S = W + Z and D = X - (Y - W), computed from the observed counts.
      The estimated p is the detector score.

Usage:
  python baselines.py --data data --schemes lsb_0.4 suniward_0.4 --seeds 0 1 2
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score


def chi_square_score(img):
    h = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    obs = h[0::2]
    exp = (h[0::2] + h[1::2]) / 2.0
    keep = exp >= 5
    if keep.sum() < 3:
        return 0.0
    stat = np.sum((obs[keep] - exp[keep]) ** 2 / exp[keep])
    df = int(keep.sum() - 1)
    return float(1.0 - chi2.cdf(stat, df))


def _sets(u, v):
    u = u.astype(np.int32).ravel()
    v = v.astype(np.int32).ravel()
    veven = (v % 2) == 0
    X = (veven & (u < v)) | (~veven & (u > v))
    Y = (veven & (u > v)) | (~veven & (u < v))
    Z = u == v
    W = ((u >> 1) == (v >> 1)) & (u != v)
    return X.sum(), Y.sum(), Z.sum(), W.sum()


def spa_estimate(img):
    """Estimated relative payload p in [0, 1] (horizontal + vertical pairs)."""
    x = img.astype(np.int32)
    Xs = Ys = Zs = Ws = 0
    for u, v in ((x[:, :-1], x[:, 1:]), (x[:-1, :], x[1:, :])):
        a, b, c, d = _sets(u, v)
        Xs, Ys, Zs, Ws = Xs + a, Ys + b, Zs + c, Ws + d
    S = float(Ws + Zs)
    D = float(Xs - (Ys - Ws))
    if S <= 0:
        return 0.0
    disc = D * D - S * float(Ws - Zs)
    if disc < 0:
        return 0.0
    k = (D + np.sqrt(disc)) / S
    return float(np.clip(1.0 - k, 0.0, 1.0))


DETECTORS = {"chi2": chi_square_score, "spa": spa_estimate}


def load_scores(folder, names, fn):
    return np.array([fn(np.array(Image.open(os.path.join(folder, n)).convert("L"))) for n in names])


def split_ids(n, seed):
    """Image-level 70/15/15 split (same rule as train.py)."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    a, b = int(0.7 * n), int(0.85 * n)
    return p[:a], p[a:b], p[b:]


def best_threshold(sc, sg):
    cand = np.unique(np.concatenate([sc, sg]))
    best, bt = -1, 0.5
    for t in cand:
        acc = 0.5 * ((sc <= t).mean() + (sg > t).mean())
        if acc > best:
            best, bt = acc, t
    return bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="root with cover/ and stego/<scheme>_<payload>/")
    ap.add_argument("--schemes", nargs="+", required=True, help="stego folder names, e.g. lsb_0.4")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results_baselines.json")
    a = ap.parse_args()

    cover_dir = os.path.join(a.data, "cover")
    names = sorted(f for f in os.listdir(cover_dir) if f.endswith(".png"))
    results = []
    cover_scores = {d: load_scores(cover_dir, names, fn) for d, fn in DETECTORS.items()}
    for sch in a.schemes:
        sdir = os.path.join(a.data, "stego", sch)
        for dname, fn in DETECTORS.items():
            sc_all = cover_scores[dname]
            sg_all = load_scores(sdir, names, fn)
            for seed in a.seeds:
                tr, va, te = split_ids(len(names), seed)
                t = best_threshold(sc_all[tr], sg_all[tr])
                acc = 0.5 * ((sc_all[te] <= t).mean() + (sg_all[te] > t).mean())
                fpr = float((sc_all[te] > t).mean())
                auc = roc_auc_score(np.r_[np.zeros(len(te)), np.ones(len(te))],
                                    np.r_[sc_all[te], sg_all[te]])
                results.append(dict(detector=dname, stego=sch, seed=seed,
                                    accuracy=float(acc), fpr=fpr, auc=float(auc), threshold=float(t)))
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"{'detector':8s} {'stego':16s} {'acc':>14s} {'fpr':>14s} {'auc':>14s}")
    for dname in DETECTORS:
        for sch in a.schemes:
            r = [x for x in results if x["detector"] == dname and x["stego"] == sch]
            f = lambda k: f"{np.mean([x[k] for x in r]):.3f}+-{np.std([x[k] for x in r]):.3f}"
            print(f"{dname:8s} {sch:16s} {f('accuracy'):>14s} {f('fpr'):>14s} {f('auc'):>14s}")


if __name__ == "__main__":
    main()
