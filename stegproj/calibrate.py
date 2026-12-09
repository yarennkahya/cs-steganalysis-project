"""
Save the calibrated (5% FPR) threshold of trained models, using the same validation split as train.py.

Usage:
  python stegproj/calibrate.py --data data --run runs/final/suniward04
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from train import SRMResNet, load_folder, pick_device, predict, split_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    device = pick_device()
    names = sorted(f for f in os.listdir(os.path.join(a.data, "cover")) if f.endswith(".png"))
    out = {}
    for mf in sorted(glob.glob(os.path.join(a.run, "model_seed*.pt"))):
        seed = int(os.path.basename(mf)[len("model_seed"):-3])
        _, va, _ = split_ids(len(names), seed)
        cover_va = load_folder(os.path.join(a.data, "cover"), [names[i] for i in va])
        model = SRMResNet().to(device)
        model.load_state_dict(torch.load(mf, map_location="cpu"))
        out[os.path.basename(mf)] = float(np.quantile(predict(model, cover_va, device), 0.95))
        print(os.path.basename(mf), out[os.path.basename(mf)])
    json.dump(out, open(os.path.join(a.run, "thresholds.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
