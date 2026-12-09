"""
Step 1: JPEG covers -> grayscale -> center crop (no resizing) -> lossless PNG.

Resizing is avoided on purpose: interpolation mixes neighbouring pixels and
destroys the fine noise statistics that steganalysis relies on. Cropping keeps
pixel values untouched. PNG is lossless, so embedding done afterwards is not
destroyed by a second JPEG compression.

Usage:
  python prepare.py --src /path/to/ALASKA2/Cover --out data/cover --n 2000 --size 256
"""
import argparse
import os
import random
import time

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with ALASKA2 cover JPEGs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000, help="number of images to use")
    ap.add_argument("--size", type=int, default=256, help="center-crop size")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".pgm")))
    random.Random(a.seed).shuffle(files)
    os.makedirs(a.out, exist_ok=True)

    done = 0
    for f in files:
        if done >= a.n:
            break
        dst = os.path.join(a.out, os.path.splitext(f)[0] + ".png")
        if os.path.exists(dst):  # already prepared
            done += 1
            continue
        src = os.path.join(a.src, f)
        if time.time() - os.path.getmtime(src) < 60:  # may still be downloading
            continue
        img = Image.open(src).convert("L")  # ITU-R 601 gray
        w, h = img.size
        if w < a.size or h < a.size:
            continue
        l, t = (w - a.size) // 2, (h - a.size) // 2
        img = img.crop((l, t, l + a.size, t + a.size))
        img.save(dst)
        done += 1
        if done % 500 == 0:
            print(f"{done}/{a.n}", flush=True)
    print(f"saved {done} images to {a.out}")


if __name__ == "__main__":
    main()
