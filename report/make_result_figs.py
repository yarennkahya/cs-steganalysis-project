"""Result figures for the final report (data read from runs/final)."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "runs/final"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888", "axes.linewidth": 0.6})
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#222", "#777"


def summ(run):
    return {(r["condition"], r["stego"]): r for r in csv.DictReader(open(f"{R}/{run}/summary.csv"))}


base = json.load(open(f"{R}/baselines.json"))
bacc = lambda d, s: 100 * np.mean([r["accuracy"] for r in base if r["detector"] == d and r["stego"] == s])

# Figure 2: accuracy vs payload (S-UNIWARD)
pl = [0.1, 0.2, 0.3, 0.4]
runs = ["suniward01", "suniward02", "suniward03", "suniward04"]
cnn = [100 * float(summ(r)[("clean", f"suniward_{p}")]["accuracy_mean"]) for r, p in zip(runs, pl)]
spa = [bacc("spa", f"suniward_{p}") for p in pl]
chi = [bacc("chi2", f"suniward_{p}") for p in pl]
fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=220)
ax.axhline(50, color=MUTED, lw=0.8, ls=(0, (3, 3)))
ax.text(0.1, 50.6, "chance", color=MUTED, fontsize=7.5)
for y, c, lab in ((cnn, BLUE, "SRM-CNN"), (spa, ORANGE, "SPA"), (chi, AQUA, "Chi-square")):
    ax.plot(pl, y, color=c, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=lab)
for x, y in zip(pl, cnn):
    ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=INK)
ax.set_xticks(pl); ax.set_xlabel("Payload (bpp)"); ax.set_ylabel("Test accuracy (%)")
ax.set_ylim(45, 68); ax.grid(axis="y", color="#ddd", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", fontsize=8)
plt.tight_layout(); plt.savefig("report/fig_payload.png", bbox_inches="tight"); plt.close()

# Figure 3: FPR of the standard model, default vs calibrated threshold
conds = ["clean", "jpeg95", "jpeg75", "noise1", "noise2"]
lab = ["Clean", "JPEG 95", "JPEG 75", "Noise σ=1", "Noise σ=2"]
s = summ("suniward04")
f05 = [100 * float(s[(c, "suniward_0.4")]["fpr_mean"]) for c in conds]
fc = [100 * float(s[(c, "suniward_0.4")]["fpr_c_mean"]) for c in conds]
x = np.arange(len(conds)); w = 0.36
fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=220)
b1 = ax.bar(x - w / 2 - 0.01, f05, w, color=BLUE, label="Threshold 0.5")
b2 = ax.bar(x + w / 2 + 0.01, fc, w, color=ORANGE, label="Threshold for 5% FPR (validation)")
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("False positive rate (%)")
ax.set_ylim(0, 90); ax.grid(axis="y", color="#ddd", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", fontsize=8)
plt.tight_layout(); plt.savefig("report/fig_fpr.png", bbox_inches="tight"); plt.close()
print("ok", cnn, spa, chi, f05, fc)
