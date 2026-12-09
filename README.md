# Steganalysis and Payload Detection: Identifying Hidden Injections in Digital Images

Computer Security course project — Eskişehir Osmangazi University, Group 7
Berat Kuş · Yaren Kahya · Şevval Salman

## Overview

This project studies how well hidden payloads in grayscale images can be detected. Two families of
detectors are compared:

- **Classical statistical detectors:** the chi-square attack and Sample Pair Analysis (SPA).
- **A learned detector:** 30 fixed SRM high-pass filters, followed by a ResNet-style CNN (about 0.61 M parameters).

Both families are evaluated against five embedding methods:

| Method | Type |
|---|---|
| LSB replacement | non-adaptive |
| LSB matching (LSBM) | non-adaptive |
| WOW | content-adaptive (simulated) |
| S-UNIWARD | content-adaptive (simulated) |
| HILL | content-adaptive (simulated) |

Payloads range from 0.1 to 0.4 bpp. The detectors are also tested under:

- JPEG recompression
- additive Gaussian noise
- cover-source mismatch (trained on ALASKA2, tested on BOSSbase)

## Data

| Dataset | Images used | Preprocessing |
|---|---|---|
| [ALASKA2](https://alaska.utt.fr) (TIFF, 256×256, grayscale) | 15,000 | none |
| [BOSSbase 1.01](http://dde.binghamton.edu/download/ImageDB/) | 2,000 (cover-source mismatch test only) | center crop to 256×256 |

Images are never resized, because interpolation destroys the noise statistics that steganalysis relies on.
All stego images are generated from the covers and stored as lossless PNG.

Splits are made by image: a cover and all of its stego versions always fall in the same split.
The split is 70 / 15 / 15 % (train / validation / test), and every experiment is repeated with seeds 0, 1 and 2.

The image data is not included in this repository, because the dataset licences do not allow redistribution.

## Method

```
cover image ──► prepare.py ──► embed.py ──► stego sets (8 × 15,000)
                                   │
              ┌────────────────────┴────────────────────┐
         baselines.py                                train.py
   chi-square attack, SPA                SRM filters (30) → TLU (T=3) → ResNet → cover / stego
```

- **Adaptive embedding** is simulated with the standard embedding simulator: ±1 changes drawn from
  cost-based probabilities, with λ chosen by bisection so that the change entropy equals the target payload.
- **Training:** Adam optimiser, cosine learning-rate schedule, cover/stego pairs in each batch.
  Smaller payloads and other schemes are fine-tuned from the S-UNIWARD 0.4 bpp model (curriculum).
- **Evaluation metrics:** accuracy, AUC, FPR at threshold 0.5, and a calibrated operating point.
  The calibrated threshold is the 95th percentile of the validation cover scores, giving a 5 % target FPR.

## Main results (test set, mean of seeds)

| Experiment | Accuracy | AUC | TPR at 5 % FPR |
|---|---|---|---|
| SPA, LSB 0.4 bpp | 98.9 % | 0.99 | – |
| SPA / chi-square, adaptive schemes | ≈ 50 % | ≈ 0.50 | – |
| CNN, S-UNIWARD 0.4 bpp | 62.6 % | 0.708 | 23.9 % |
| CNN, S-UNIWARD 0.3 / 0.2 / 0.1 bpp | 60.7 / 57.6 / 53.2 % | 0.678 / 0.628 / 0.554 | 21.2 / 17.4 / 10.5 % |
| CNN, WOW 0.4 bpp | 62.9 % | 0.713 | 24.7 % |
| CNN, HILL 0.4 bpp | 64.0 % | 0.730 | 26.3 % |
| CNN, LSBM 0.4 bpp | 82.0 % | 0.925 | 62.7 % |
| CNN, S-UNIWARD 0.4 bpp → BOSSbase (cover-source mismatch) | 58.7 % | 0.652 | 13.4 % |

Additional findings:

- **Distortions:** under JPEG recompression (QF 95, QF 75) and Gaussian noise (σ = 1, 2) the AUC of the
  CNN drops to about 0.50.
- **Robust training:** training with distorted copies of the training images did not restore detection.

All numbers can be found in `runs/final/*/summary.csv`.

## Repository structure

| Path | Content |
|---|---|
| `stegproj/prepare.py` | grayscale conversion, center crop, lossless PNG |
| `stegproj/embed.py` | stego generation (LSB, LSBM, WOW, S-UNIWARD, HILL) |
| `stegproj/baselines.py` | chi-square attack and SPA |
| `stegproj/train.py` | SRM-CNN model, training and evaluation under distortions |
| `stegproj/calibrate.py` | calibrated decision threshold (5 % FPR on validation covers) |
| `stegproj/score_image.py` | scores individual images with a trained model |
| `stegproj/show_example.py` | cover / stego / difference-map figure |
| `stegproj/make_synthetic.py` | synthetic images for quick code tests |
| `download_alaska.sh`, `boss_fetch.py` | dataset download |
| `run_final.sh`, `run_csm.sh` | full experiment pipeline |
| `demo/demo_run.sh` | short end-to-end demo on 1,000 images (about 2 minutes) |
| `runs/final/` | results (`summary.csv`, `results.json`) and trained models (`model_seed*.pt`) |
| `logs/` | logs of the full experiment runs |
| `report/` | scripts that generate the report figures |

## Reproducing the experiments

Set up the environment:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Download the data and run all experiments:

```bash
bash download_alaska.sh 15000
.venv/bin/python boss_fetch.py 2000 boss_raw/BOSSbase_1.01
./run_final.sh && ./run_csm.sh
```

The full pipeline takes about 12 hours on an Apple M3 (PyTorch MPS backend).
CUDA and CPU are used automatically when available.

Score your own images with a trained model:

```bash
.venv/bin/python stegproj/score_image.py --model runs/final/suniward04/model_seed0.pt image1.png image2.png
```
