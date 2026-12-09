"""
Stego generation for spatial-domain steganalysis experiments.

Schemes
  lsb      : LSB replacement (random message bits, random pixel positions)
  lsbm     : LSB matching (+-1), random positions
  suniward : S-UNIWARD costs  (Holub et al., 2014)
  wow      : WOW costs        (Holub & Fridrich, 2012)
  hill     : HILL costs       (Li et al., 2014)

For the three adaptive schemes the embedding is *simulated*: pixel change
probabilities are derived from the distortion costs (Gibbs distribution) and
the lambda that gives the requested payload entropy is found by bisection.
This is the standard "embedding simulator" used in the steganography
literature; it does not run a real syndrome-trellis code (STC), so no actual
message is recoverable, but the statistical effect on the image is the same
as the ideal-coder limit.

Payload is in bits per pixel (bpp) of the 8-bit grayscale image.
"""
import argparse
import hashlib
import os
from multiprocessing import Pool

import numpy as np
import pywt
from PIL import Image
from scipy.signal import fftconvolve
from scipy import ndimage as ndi

WET = 1e10  # cost of a forbidden change (e.g. +1 on a 255 pixel)


# ----------------------------------------------------------------------------
# Distortion costs
# ----------------------------------------------------------------------------
def _wavelet_filters():
    w = pywt.Wavelet("db8")
    h = np.array(w.dec_lo)
    g = np.array(w.dec_hi)
    return [np.outer(h, g), np.outer(g, h), np.outer(g, g)]


def _directional_residuals(x, K, pad=15):
    """Full-mode residual of the mirror-padded image. Returns (W, pad)."""
    xp = np.pad(x, pad, mode="symmetric")
    W = fftconvolve(xp, K, mode="full")
    return W


def _spread(R, K, pad=15):
    """rho(i,j) = sum_ab |K[a,b]| * R[i+a, j+b]  (effect of a +-1 change at (i,j))."""
    out = fftconvolve(R, np.abs(K)[::-1, ::-1], mode="valid")
    return out[pad:-pad, pad:-pad]


def cost_suniward(x, sigma=2.0 ** -6):
    x = x.astype(np.float64)
    rho = np.zeros_like(x)
    for K in _wavelet_filters():
        W = _directional_residuals(x, K)
        rho += _spread(1.0 / (np.abs(W) + sigma), K)
    return rho


def cost_wow(x, p=-1.0, eps=1e-6):
    x = x.astype(np.float64)
    acc = np.zeros_like(x)
    for K in _wavelet_filters():
        W = _directional_residuals(x, K)
        xi = _spread(np.abs(W), K)
        acc += (xi + eps) ** p
    return acc ** (-1.0 / p)


def cost_hill(x):
    x = x.astype(np.float64)
    KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64)
    L1 = np.ones((3, 3)) / 9.0
    L2 = np.ones((15, 15)) / 225.0
    R = ndi.correlate(x, KB, mode="reflect")
    xi = ndi.correlate(np.abs(R), L1, mode="reflect")
    return ndi.correlate(1.0 / (xi + 1e-10), L2, mode="reflect")


COSTS = {"suniward": cost_suniward, "wow": cost_wow, "hill": cost_hill}


# ----------------------------------------------------------------------------
# Embedding simulator (+-1, ternary)
# ----------------------------------------------------------------------------
def _probs(rho_p, rho_m, lam):
    a = np.exp(-lam * rho_p)
    b = np.exp(-lam * rho_m)
    Z = 1.0 + a + b
    return a / Z, b / Z


def _entropy_bits(pp, pm):
    p0 = 1.0 - pp - pm

    def f(p):
        p = np.clip(p, 1e-300, 1.0)
        return -p * np.log2(p)

    return float(np.sum(f(pp) + f(pm) + f(p0)))


def find_lambda(rho_p, rho_m, bits):
    """Bisection on log(lambda): entropy is decreasing in lambda."""
    lo, hi = -30.0, 30.0  # log-lambda range
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pp, pm = _probs(rho_p, rho_m, np.exp(mid))
        if _entropy_bits(pp, pm) > bits:
            lo = mid
        else:
            hi = mid
    return np.exp(0.5 * (lo + hi))


def embed_adaptive(x, scheme, payload, rng):
    rho = np.minimum(COSTS[scheme](x), WET)
    rho_p, rho_m = rho.copy(), rho.copy()
    rho_p[x == 255] = WET
    rho_m[x == 0] = WET
    lam = find_lambda(rho_p, rho_m, payload * x.size)
    pp, pm = _probs(rho_p, rho_m, lam)
    r = rng.random(x.shape)
    y = x.astype(np.int16)
    y[r < pp] += 1
    y[(r >= pp) & (r < pp + pm)] -= 1
    return y.astype(np.uint8)


# ----------------------------------------------------------------------------
# LSB schemes
# ----------------------------------------------------------------------------
def embed_lsb_replace(x, payload, rng):
    flat = x.flatten().astype(np.uint8)
    n = int(round(payload * flat.size))
    idx = rng.choice(flat.size, n, replace=False)
    bits = rng.integers(0, 2, n).astype(np.uint8)
    flat[idx] = (flat[idx] & 0xFE) | bits
    return flat.reshape(x.shape)


def embed_lsb_match(x, payload, rng):
    flat = x.flatten().astype(np.int16)
    n = int(round(payload * flat.size))
    idx = rng.choice(flat.size, n, replace=False)
    bits = rng.integers(0, 2, n)
    mism = (flat[idx] & 1) != bits
    idx = idx[mism]
    step = rng.choice([-1, 1], idx.size)
    step[(flat[idx] == 0)] = 1
    step[(flat[idx] == 255)] = -1
    flat[idx] += step
    return flat.reshape(x.shape).astype(np.uint8)


def embed(x, scheme, payload, seed):
    rng = np.random.default_rng(seed)
    if scheme == "lsb":
        return embed_lsb_replace(x, payload, rng)
    if scheme == "lsbm":
        return embed_lsb_match(x, payload, rng)
    if scheme in COSTS:
        return embed_adaptive(x, scheme, payload, rng)
    raise ValueError(scheme)


def _seed(name, scheme, payload):
    h = hashlib.md5(f"{name}|{scheme}|{payload}".encode()).hexdigest()
    return int(h[:8], 16)


def _job(args):
    src, dst, scheme, payload = args
    if os.path.exists(dst):
        return 0
    x = np.array(Image.open(src).convert("L"))
    y = embed(x, scheme, payload, _seed(os.path.basename(src), scheme, payload))
    Image.fromarray(y, "L").save(dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True, help="folder with cover PNGs")
    ap.add_argument("--out", required=True, help="root output folder, e.g. data/stego")
    ap.add_argument("--schemes", nargs="+", default=["suniward"],
                    choices=["lsb", "lsbm", "suniward", "wow", "hill"])
    ap.add_argument("--payloads", nargs="+", type=float, default=[0.4])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.cover) if f.lower().endswith(".png"))
    jobs = []
    for s in a.schemes:
        for p in a.payloads:
            d = os.path.join(a.out, f"{s}_{p}")
            os.makedirs(d, exist_ok=True)
            jobs += [(os.path.join(a.cover, f), os.path.join(d, f), s, p) for f in files]
    print(f"{len(files)} covers, {len(jobs)} jobs")
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
