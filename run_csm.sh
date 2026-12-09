#!/bin/bash
# cover-source mismatch: models trained on ALASKA2, tested on 2,000 BOSSbase 1.01 images (center crop 256)
set -e
cd "$(dirname "$0")"
P=.venv/bin/python
R=runs/final
[ -d data_boss/cover ] || $P stegproj/prepare.py --src boss_raw/BOSSbase_1.01 --out data_boss/cover --n 2000 --size 256
$P stegproj/embed.py --cover data_boss/cover --out data_boss/stego --schemes suniward --payloads 0.4 --workers 6
for m in suniward04 robust; do
  $P stegproj/train.py --data data --stego suniward_0.4 --eval_only --init $R/$m --seeds 0 1 2 --conditions clean --cross data_boss --out $R/csm_$m
done
