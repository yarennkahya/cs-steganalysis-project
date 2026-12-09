#!/bin/bash
# Short demo of the whole pipeline on a 1,000-image subset (takes about 3 minutes).
# The full experiments are in run_final.sh (15,000 images, ~12 hours).
set -e
cd "$(dirname "$0")/.."
P=.venv/bin/python
D=demo/data_small
if [ ! -d $D ]; then
  mkdir -p $D/cover $D/stego/lsb_0.4 $D/stego/suniward_0.4
  for f in $(ls data/cover | head -1000); do
    ln -s "$PWD/data/cover/$f" $D/cover/$f
    ln -s "$PWD/data/stego/lsb_0.4/$f" $D/stego/lsb_0.4/$f
    ln -s "$PWD/data/stego/suniward_0.4/$f" $D/stego/suniward_0.4/$f
  done
fi
echo "=== 1) Classical baselines (chi-square, SPA) on 1,000 images"
$P stegproj/baselines.py --data $D --schemes lsb_0.4 suniward_0.4 --seeds 0 --out demo/baselines_demo.json
echo
echo "=== 2) SRM-CNN training, LSB replacement 0.4 bpp, 3 epochs"
$P stegproj/train.py --data $D --stego lsb_0.4 --epochs 3 --seeds 0 --conditions clean jpeg75 noise1 --out demo/run_demo
