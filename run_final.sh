#!/bin/bash
# Final experiments (15,000 ALASKA2 covers + BOSSbase for cover-source mismatch)
set -e
cd "$(dirname "$0")"
P=.venv/bin/python
T="$P stegproj/train.py --data data"
R=runs/final
stamp() { echo "=== $(date '+%F %T') $*"; }

stamp prepare
$P stegproj/prepare.py --src alaska_tiff256 --out data/cover --n 15000 --size 256
stamp embed
$P stegproj/embed.py --cover data/cover --out data/stego --schemes lsb lsbm suniward wow hill --payloads 0.4 --workers 6
$P stegproj/embed.py --cover data/cover --out data/stego --schemes suniward --payloads 0.1 0.2 0.3 --workers 6
stamp baselines
$P stegproj/baselines.py --data data --schemes lsb_0.4 lsbm_0.4 suniward_0.4 wow_0.4 hill_0.4 suniward_0.1 suniward_0.2 suniward_0.3 --seeds 0 1 2 --out $R/baselines.json

stamp "E1 main S-UNIWARD 0.4"
$T --stego suniward_0.4 --epochs 12 --seeds 0 1 2 --out $R/suniward04
stamp "E2 cross-scheme eval"
$T --stego suniward_0.4 --eval_stego suniward_0.4 wow_0.4 hill_0.4 lsbm_0.4 lsb_0.4 --eval_only --init $R/suniward04 --seeds 0 1 2 --conditions clean --out $R/crossscheme
stamp "E3 robust training"
$T --stego suniward_0.4 --init $R/suniward04 --robust 0.5 --lr 5e-4 --epochs 4 --seeds 0 1 2 --out $R/robust
stamp "E4 payloads (curriculum)"
$T --stego suniward_0.3 --init $R/suniward04 --lr 5e-4 --epochs 4 --seeds 0 --out $R/suniward03
$T --stego suniward_0.2 --init $R/suniward03 --lr 5e-4 --epochs 4 --seeds 0 --out $R/suniward02
$T --stego suniward_0.1 --init $R/suniward02 --lr 5e-4 --epochs 4 --seeds 0 --out $R/suniward01
stamp "E5 other schemes"
$T --stego wow_0.4  --init $R/suniward04 --lr 5e-4 --epochs 4 --seeds 0 --out $R/wow04
$T --stego hill_0.4 --init $R/suniward04 --lr 5e-4 --epochs 4 --seeds 0 --out $R/hill04
$T --stego lsbm_0.4 --init $R/suniward04 --lr 5e-4 --epochs 4 --seeds 0 --out $R/lsbm04
stamp done
