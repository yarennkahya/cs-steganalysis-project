"""Pipeline diagram used in the methodology section of the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

steps = [
    ("ALASKA2: 15,000\n256×256 gray TIFF\n+ BOSSbase: 2,000\n(source mismatch)", "#e8eef7"),
    ("Lossless PNG\n(crop only,\nno resize,\nno JPEG)", "#e8eef7"),
    ("Stego generation\nLSB, LSBM, WOW,\nHILL, S-UNIWARD\n(0.1–0.4 bpp)", "#fdf0e0"),
    ("Image-level split\n70/15/15\n× 3 seeds", "#eef6ea"),
]
dets = [("Classical baselines\nchi-square, SPA", "#f3e9f7"),
        ("SRM (30 filters, TLU)\n→ ResNet-style CNN\nstandard / robust\ntraining", "#f3e9f7")]
evalbox = ("Evaluation\nclean, JPEG 95/75,\nnoise σ=1/2,\nBOSSbase\nAcc., FPR, AUC,\nTPR at 5% FPR", "#fbe7e7")

fig, ax = plt.subplots(figsize=(10, 3.2), dpi=200)
ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
w, h = 1.55, 1.25


def box(x, y, text, color, ww=w, hh=h):
    ax.add_patch(FancyBboxPatch((x, y), ww, hh, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc=color, ec="#444", lw=0.8))
    ax.text(x + ww / 2, y + hh / 2, text, ha="center", va="center", fontsize=7.5, family="serif")


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333"))


y = 1.0
xs = [0.1, 1.9, 3.7, 5.5]
for x, (t, c) in zip(xs, steps):
    box(x, y, t, c)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(a + w, y + h / 2, b, y + h / 2)
dx = 7.3
box(dx, 1.85, dets[0][0], dets[0][1], ww=1.3, hh=0.9)
box(dx, 0.2, dets[1][0], dets[1][1], ww=1.3, hh=1.2)
arrow(xs[-1] + w, y + h / 2, dx, 2.3)
arrow(xs[-1] + w, y + h / 2, dx, 0.8)
box(8.85, 0.6, evalbox[0], evalbox[1], ww=1.1, hh=2.0)
arrow(dx + 1.3, 2.3, 8.85, 1.9)
arrow(dx + 1.3, 0.8, 8.85, 1.3)
plt.tight_layout(pad=0.1)
plt.savefig("report/pipeline_final.png", bbox_inches="tight")
print("saved report/pipeline.png")
