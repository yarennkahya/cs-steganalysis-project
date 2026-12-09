"""
ONLY FOR TESTING THE CODE (not for the report!).
Creates a fake 'ALASKA2-like' folder of JPEGs (QF 75/90/95) from random crops
of the sample images that ship with scikit-image.

  python make_synthetic.py --out fake_alaska --n 300
"""
import argparse
import os

import numpy as np
from PIL import Image
import skimage.data as d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    names = ["camera", "coins", "moon", "astronaut", "coffee", "chelsea", "rocket",
             "brick", "grass", "gravel", "horse", "clock", "immunohistochemistry",
             "hubble_deep_field", "retina"]
    imgs = []
    for n in names:
        im = np.array(getattr(d, n)())
        if min(im.shape[:2]) >= a.size:
            imgs.append(im)
    os.makedirs(a.out, exist_ok=True)
    for i in range(a.n):
        im = imgs[rng.integers(len(imgs))]
        h, w = im.shape[:2]
        y, x = rng.integers(0, h - a.size + 1), rng.integers(0, w - a.size + 1)
        crop = im[y:y + a.size, x:x + a.size]
        pil = Image.fromarray(crop)
        pil.save(os.path.join(a.out, f"{i:05d}.jpg"), quality=int(rng.choice([75, 90, 95])))
    print("wrote", a.n, "jpegs to", a.out)


if __name__ == "__main__":
    main()
