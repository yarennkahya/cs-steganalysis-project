"""
Cover vs. stego example: cover image, stego image and the difference map, for several embedding methods.
Also copies the images to demo/images/ so they can be scored with score_image.py.

Usage:
  python stegproj/show_example.py --data data --image 00042.png --out demo/example_00042.png
"""
import argparse
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image

SETS = [("lsb_0.4", "LSB replacement 0.4 bpp"), ("lsbm_0.4", "LSB matching 0.4 bpp"),
        ("suniward_0.4", "S-UNIWARD 0.4 bpp"), ("suniward_0.1", "S-UNIWARD 0.1 bpp")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--image", required=True, help="file name, e.g. 00042.png")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    load = lambda d: np.array(Image.open(os.path.join(a.data, d, a.image)).convert("L")).astype(int)
    cover = load("cover")
    os.makedirs("demo/images", exist_ok=True)
    stem = os.path.splitext(a.image)[0]
    shutil.copy(os.path.join(a.data, "cover", a.image), f"demo/images/{stem}_cover.png")

    cmap = ListedColormap(["#2a78d6", "#ffffff", "#eb6834"])  # -1 blue, 0 white, +1 orange
    fig, ax = plt.subplots(2, len(SETS) + 1, figsize=(3 * (len(SETS) + 1), 6.2), dpi=150)
    ax[0, 0].imshow(cover, cmap="gray", vmin=0, vmax=255); ax[0, 0].set_title("Cover (original)")
    ax[1, 0].axis("off")
    ax[1, 0].text(0.05, 0.5, "Difference map\nstego − cover\n\norange: +1\nblue: −1\nwhite: unchanged",
                  fontsize=10, va="center", family="serif")
    for j, (s, title) in enumerate(SETS, 1):
        st = load(os.path.join("stego", s))
        diff = np.clip(st - cover, -1, 1)
        shutil.copy(os.path.join(a.data, "stego", s, a.image), f"demo/images/{stem}_{s}.png")
        ax[0, j].imshow(st, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(f"Stego: {title}")
        ax[1, j].imshow(diff, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax[1, j].set_title(f"{100 * (diff != 0).mean():.1f}% of pixels changed")
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    plt.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    plt.savefig(a.out, bbox_inches="tight")
    print("saved", a.out, "and demo/images/")


if __name__ == "__main__":
    main()
