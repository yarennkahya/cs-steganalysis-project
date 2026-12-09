"""
Score single images with a trained SRM-CNN model.

For each image it prints the stego probability and the decision with two thresholds:
  - 0.5 (default)
  - the calibrated threshold chosen on the validation covers for a 5% false-positive rate
    (stored next to the model in thresholds.json, created by calibrate.py)

Usage:
  python stegproj/score_image.py --model runs/final/suniward04/model_seed0.pt image1.png image2.png ...
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from train import SRMResNet, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model_seed<k>.pt file")
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()

    device = pick_device()
    model = SRMResNet().to(device)
    model.load_state_dict(torch.load(a.model, map_location="cpu"))
    model.eval()

    thr = None
    tfile = os.path.join(os.path.dirname(a.model), "thresholds.json")
    key = os.path.basename(a.model)
    if os.path.exists(tfile):
        thr = json.load(open(tfile)).get(key)

    print(f"model: {a.model}   device: {device}")
    print(f"calibrated threshold (5% FPR on validation covers): {thr:.4f}" if thr else "no calibrated threshold")
    print(f"{'image':45s} {'P(stego)':>9s} {'thr 0.5':>9s} {'calibrated':>11s}")
    for path in a.images:
        x = np.array(Image.open(path).convert("L"), dtype=np.float32)
        with torch.no_grad():
            p = F.softmax(model(torch.from_numpy(x)[None, None].to(device)), dim=1)[0, 1].item()
        d05 = "STEGO" if p > 0.5 else "clean"
        dc = ("STEGO" if p > thr else "clean") if thr else "-"
        name = os.path.join(os.path.basename(os.path.dirname(path)), os.path.basename(path))
        print(f"{name:45s} {p:9.4f} {d05:>9s} {dc:>11s}")


if __name__ == "__main__":
    main()
