#!/bin/bash
# ALASKA2 (alaska.utt.fr) 256x256 grayscale uncompressed TIFF, first N images, 4 parallel
N=${1:-2000}
OUT=alaska_tiff256
seq ${2:-1} $N | xargs -P ${3:-4} -I{} sh -c 'f=$(printf "%05d" {}).tif; [ -s '"$OUT"'/$f ] || curl -sfL -o '"$OUT"'/$f https://alaska.utt.fr/DATASETS/ALASKA_v2_TIFF_256_GrayScale/$f'
echo "done: $(ls '"$OUT"' | wc -l) files"
