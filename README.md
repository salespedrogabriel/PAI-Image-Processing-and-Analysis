# [PAI] Image Processing and Analysis — Semantic Segmentation of Underwater Ship Hull Inspections

* **Course:** PAI
* **Semester:** 2026.2
* **Supervisor:** Manoela Kohler
* **Start Date:** July 22th
* **End Date:** August 30th
* **Group Members:**
  * Pedro Gabriel Serodio Sales

**Repository:** <https://github.com/salespedrogabriel/PAI-Image-Processing-and-Analysis>

## Problem description

Ship hull inspection by ROVs (remotely operated vehicles) generates large volumes of
underwater images that must be analyzed to identify the state of conservation of the hull:
marine growth, corrosion, paint peeling, structural defects, anodes, valves, propellers,
etc. The goal of this work is the **semantic segmentation** of these images — classifying
each pixel into one of the 11 classes of the LIACi dataset — using deep segmentation models
(SegFormer and convolutional baselines), with a focus on handling the strong class imbalance
(rare classes such as `defect` and `corrosion`) and on detailed per-class evaluation.

## Dataset

We use the **LIACi** subset of the **AQUABENCH** benchmark (`TorbenGl/AQUABENCH`, config
`liaci`), a reformulation of the LIACi dataset (Waszak et al., *IEEE JOE*, 2023) with
standardized splits, resolution, and background convention:

* 11 classes: `background`, `sea_chest_grating`, `paint_peel`, `over_board_valve`,
  `defect`, `corrosion`, `propeller`, `anode`, `bilge_keel`, `marine_growth`, `ship_hull`.
* Splits: 1,233 training images, 137 validation, and 191 test, at 576×1024.
* Strong imbalance (pixel frequency in training): `ship_hull` 46.1%,
  `background` 22.0%, `marine_growth` 9.3%, `propeller` 8.0%, `sea_chest_grating` 7.7%,
  `paint_peel` 3.25%, `bilge_keel` 1.87%, `corrosion` 0.62% (139 images),
  `anode` 0.56%, `over_board_valve` 0.33% (100 images), `defect` 0.21% (52 images).
* Official benchmark metric: **mIoU over the foreground classes (excluding
  `background`)**. We also report mIoU with all classes, pixel accuracy,
  precision/recall/F1, and per-class IoU.
* LIACi license: CC BY-NC-SA 4.0 (non-commercial use). Cite Waszak et al. (2023) and
  Globisch & Oehmcke (2026, AQUABENCH).

## Methodology

### Preprocessing and augmentation

* Images resized with `SegformerImageProcessor` (ImageNet normalization), keeping masks
  aligned via `segmentation_maps` (nearest). Working resolution 384×672 (multiple of 32,
  aspect ≈ 9:16) and, in the resolution experiments, the native 576×1024.
* Augmentation on training only: full dihedral group (flips + 90° rotations), random
  crop/scale (0.75–1.0), photometric jitter (brightness/contrast/color, gamma, Gaussian
  blur, and noise), simulating the ROV's illumination/turbidity variations. The default
  profile `--aug strong_v2` adds arbitrary rotation (±25°), random affine (scale 0.8–1.2,
  translation ±8%, shear ±8°; mask in nearest mode and borders ignored with `255`), and a
  stronger ColorJitter (including hue); `--aug strong` reproduces the previous
  augmentation. The `--defect-crop-prob` flag (default `0.5`) applies, with that
  probability, a crop/zoom around a `defect` pixel in images that contain it (scale
  55–85%), keeping the mask aligned.

### Models and training

* **SegFormer B0** (`nvidia/mit-b0` or initialization `nvidia/segformer-b0-finetuned-ade-512-512`),
  with a decoding head for 11 classes.
* Loss: cross-entropy weighted by 1/√frequency (with clip) and focal / Dice variants;
  weights computed on the training split.
* AdamW optimizer, cosine scheduler, 5% warmup, fp16 (AMP), `seed=42`.
* Best model selection by **foreground mIoU on validation**; the test set is reserved for
  the final evaluation.
* Oversampling of images with rare classes: the default `--oversample defect` repeats
  `defect` 6× while keeping the repeats of the other rare classes; `--oversample rare`
  repeats the rare classes (`defect` 3×) and `--oversample none` disables it.
* TTA (test-time augmentation) by horizontal flip at evaluation time.
* CNN baselines: U-Net (MobileNetV2) and DeepLabV3+ (ResNet-50) via
  `segmentation_models_pytorch`, same data/loss/augmentation pipeline.

### Metrics and artifacts

Each run saves to `runs/<exp>_<timestamp>/`: `config.json`, training/validation logs (CSV),
mIoU curve, absolute and normalized confusion matrices (CSV/PNG), per-class metrics (CSV),
`summary.json`, and sample figures. `compare_runs.py` consolidates the experiments.

* **Use of samples**: during training, the `Trainer` uses `RandomSampler` (shuffles all
  samples in the index, including those repeated by oversampling, every epoch; `seed`
  controls the order) and `dataloader_drop_last=False`, so all samples are seen per epoch.
  Validation and test are evaluated in full with `shuffle=False` (the order is fixed, but
  no image is discarded; `num_samples` in `config.json` matches the split). The figures in
  `samples/` are only an illustrative selection: `--samples-mode best_worst` picks the
  worst/best by foreground IoU, `random` picks randomly without replacement, and `mixed`
  (default) takes 1 worst + 1 best + the rest randomly without repetition;
  `--samples-seed` fixes the seed (if omitted, a new seed is generated per evaluation and
  recorded). The file `samples/samples.json` records the indices, the reason, and the seed,
  and old `sample_*.png` figures are removed before saving (avoiding accumulation in the
  `test/` and `val_eval/` folders of a training run reused by several `eval_model.py`
  calls).

* `per_class_metrics.csv` is written in pt-BR format for direct reading in Excel: `;`
  delimiter, `,` decimal separator, metrics in 0–1 with 4 decimals (`0,8455`), and integer
  `support`. `summary.json` remains numeric for scripts/comparisons.
* `epoch_metrics.csv` records per epoch: `epoch`, `train_loss`,
  `train_pixel_accuracy`, `train_precision`, `train_recall`, `train_f1`,
  `val_pixel_accuracy`, `val_precision`, `val_recall`, `val_f1`,
  `test_pixel_accuracy`, `test_precision`, `test_recall`, `test_f1`,
  `train_time_s`, `val_time_s`, `test_time_s`, `epoch_time_s`, with a final `TOTAL` row
  summing the times. Training metrics are collected online during the loop (no extra pass),
  validation metrics come from the Trainer's `compute_metrics`, and test metrics come from
  an evaluation of the test split at the end of each epoch, without TTA. The
  `*_pixel_accuracy` columns are the fraction of correct pixels (percentage, e.g. `77,25%`);
  `*_precision`, `*_recall`, and `*_f1` are macro averages over the classes present
  (`0,8455`); times in seconds (`123,45`). In `summary.json`, `pixel_accuracy` is the pixel
  accuracy and `mean_accuracy` (= `macro_recall`) is the average per-class recall.
  Note: training metrics are computed over **augmented and oversampled** batches (defect
  crops, rotations/affine, ignored borders), so training macro recall is inflated and should
  not be compared directly with validation/test. The totals are also in `run_info.json` and
  in the model config (`timings`). `--clean-train-eval N` evaluates at the end the best
  checkpoint on `N` training images without augmentation, saving to `runs/.../train_eval/`
  to measure overfitting honestly.
* `eval_model.py` keeps its own run folder and also copies the results to the training
  folder that produced the model (`runs/<train>/test/`, or `runs/<train>/val_eval/` for
  `--split val`). The `summary.json` records the total evaluation time in
  `metrics.eval_time_s`.

## How to run

The defaults of `train.py` correspond to the main recipe: SegFormer B0 initialized from
`nvidia/segformer-b0-finetuned-ade-512-512`, 384×672, `aug=strong_v2`,
`oversample=defect`, `defect-crop-prob=0.5`, weighted CE, cosine, lr 1e-4, 60 epochs,
batch 2 × grad-accum 8 (effective 16), fp16. The final model is saved to
`experiments/<exp>/model` and the logs to `runs/<exp>_<timestamp>/` (including the
validation evaluation with per-class metrics in `runs/.../val/`).

```powershell
# Training (main recipe; override flags to vary experiments)
python train.py

# Test evaluation: automatically uses the most recent model in experiments/*/model
# (fallback: ./segformer-liaci-final), with horizontal-flip TTA by default
python eval_model.py

# Optional: specify model/no TTA/validation
python eval_model.py --model-dir experiments/segformer/model --split val --tta none

# CNN baseline (UNet MobileNetV2)
python train_cnn.py --exp e7_unet_mnv2 --arch unet --encoder mobilenet_v2

# Baselines/ablations: previous recipe or without the defect adjustments
python train.py --exp baseline_old --aug strong --oversample none --defect-crop-prob 0
python train.py --exp e_def_aug --aug strong_v2 --oversample none --defect-crop-prob 0
python train.py --exp e_def_os --aug strong_v2 --oversample defect --defect-crop-prob 0

# Optional: complementary loss/weight adjustment (no code changes)
python train.py --exp e_def_loss --loss weighted_ce_dice --weight-clip-max 4.0

# Experiment comparison
python compare_runs.py
```

> Note: `data.py` sets `USE_HUB_KERNELS=NO`, disabling the optional remote kernelization
> of `transformers` (which may try to download kernels from the HF Hub and fail with
> HTTP 429 during `model.eval()`). The model uses the standard PyTorch fallback.

## Experiments and results

### Baseline (E0)

SegFormer B0 initialized from `nvidia/mit-b0`, 384×672 resolution, plain CE, AdamW
lr 6e-5 (linear), 40 epochs, effective batch 8. Best epoch by validation: 36.
Test (191 images): **mIoU all classes 0.478 | foreground mIoU 0.451 | pixel
accuracy 0.821**.

| class | IoU | F1 | precision | recall | support (px) |
|---|---|---|---|---|---|
| ship_hull | 0.773 | 0.872 | 0.852 | 0.893 | 22,406,756 |
| propeller | 0.737 | 0.849 | 0.809 | 0.892 | 4,173,991 |
| sea_chest_grating | 0.717 | 0.835 | 0.790 | 0.885 | 3,793,526 |
| over_board_valve | 0.644 | 0.784 | 0.734 | 0.841 | 157,687 |
| marine_growth | 0.464 | 0.634 | 0.713 | 0.570 | 3,920,447 |
| bilge_keel | 0.448 | 0.618 | 0.625 | 0.612 | 1,246,316 |
| anode | 0.390 | 0.561 | 0.604 | 0.524 | 195,606 |
| paint_peel | 0.291 | 0.451 | 0.438 | 0.464 | 1,454,438 |
| corrosion | 0.042 | 0.081 | 0.320 | 0.046 | 476,696 |
| defect | 0.000 | 0.000 | 0.000 | 0.000 | 20,477 |
| *(background)* | 0.747 | 0.855 | 0.887 | 0.825 | 11,441,228 |

Main confusions: `corrosion` → marine_growth (42%), paint_peel (25%), and ship_hull
(21%); `defect` → propeller (68%); `paint_peel` → ship_hull (26%). The bottleneck is in
the rare/surface classes, motivating weighted loss, native resolution, stronger
augmentation, initialization with a pre-trained decoder, and oversampling.

### TTA (E1)

On the baseline, on validation: without TTA foreground mIoU 0.4405; with horizontal flip
0.4434; with H+V flip 0.4401. We adopted horizontal-flip TTA for the final evaluation.

### Recipe v1 (E2)

SegFormer B0 initialized from `nvidia/segformer-b0-finetuned-ade-512-512`, 384×672
resolution, strong augmentation, weighted CE (1/√frequency), cosine, lr 1e-4, 60 epochs,
effective batch 16, fp16. Best epoch by validation: 44 (**val foreground mIoU 0.505**).
Test with horizontal-flip TTA: **mIoU all 0.488 | foreground mIoU 0.464 | pixel
accuracy 0.810**. Highlights: `corrosion` 0.042 → **0.238** (recall 0.47),
`anode` 0.390 → 0.434, `marine_growth` 0.464 → 0.505, `over_board_valve` 0.644 → 0.531;
`defect` remained 0.000 (rarest class).

### Recipe v2 (run `segformer_2026-12-21_09-36-34`) and diagnosis

Configuration: SegFormer B0 ADE-512, 384×672, `aug=strong_v2`, `defect_crop_prob=0.5`,
`oversample=defect`, weighted CE, cosine lr 1e-4, 60 epochs, batch 2 × grad_accum 8
(effective 16), `weight_decay=0.01`, fp16. Best validation: epoch 49, **foreground mIoU
0.5270** (total mIoU 0.5495, pixel acc 84.5%, macro F1 0.6851). Test with hflip TTA (run
`2026-12-21_17-12-27`): **foreground mIoU 0.4905 | total mIoU 0.5133 | pixel acc 81.5% |
macro P 0.642 / R 0.704 / F1 0.657**.

Main confusions on test (rows = true):
- `defect`: IoU 0.188, recall 26.2%, precision 39.7%; 47.0% becomes `propeller`, 17.6%
  `sea_chest_grating` (class with 0.04% of test pixels and 52 training images).
- `corrosion`: IoU 0.312, recall 40.0%, precision 58.6%; 31.7% becomes `marine_growth`,
  10.8% `paint_peel`, 10.4% `ship_hull`.
- `paint_peel`: IoU 0.340, recall 57.9%, precision 45.1%; 19.5% becomes `ship_hull`,
  6.5% `marine_growth`.
- `over_board_valve` (R 93.9% / P 54.6%) and `anode` (R 79.9% / P 41.8%) are
  over-predicted; `ship_hull` is the main destination of false positives and errors.
- `marine_growth`: recall 55.1%, precision 71.0%; 16.6% becomes `propeller`.

Metric interpretation: `pixel_accuracy` (81.5%) is dominated by the 5 classes that
account for 92.8% of the pixels (`ship_hull` 45.5%, `background` 23.2%, `propeller` 8.5%,
`marine_growth` 8.0%, `sea_chest_grating` 7.7%), whereas precision/recall/F1 are macro
averages over 11 classes (equal weight for `defect` and `ship_hull`). The closeness between
pixel accuracy and macro recall on training comes from the oversampling/defect crops and
the augmentations, which inflate online macro recall; validation and test are the
reference.

Regularization and optimization:
- Regularization is already in place: `weight_decay=0.01` in AdamW is decoupled weight
  decay (L2 effect), plus `drop_path_rate=0.1` and `classifier_dropout_prob=0.1`. Light
  hidden/attention dropout can be tested (e.g. 0.05) via `--hidden-dropout` /
  `--attention-dropout`. L1 is not recommended for SegFormer (it would require a custom
  penalty and tends to harm representations); prefer tuning weight decay or augmentation.
  The current bottleneck is underfitting of rare classes, not classic overfitting.
- LR: cosine+warmup worked and the best checkpoint occurred at the end of the curve (LR
  already low). Constant LR `1e-4` tends to oscillate; if testing constant, use `3e-5–5e-5`
  with warmup (`--scheduler constant_with_warmup --warmup-ratio 0.05`) and selection by
  best validation. Alternative: `--scheduler cosine_with_min_lr --min-lr-ratio 0.05` so the
  LR does not reach zero.
- Batch: SegFormer uses LayerNorm (not BatchNorm), so small batches do not degrade
  statistics. `--batch-size 4 --grad-accum 4` keeps the effective 16 and tends to improve
  throughput; effective 32 (`4 × 8`) is possible with LR/epoch adjustment.
- AdamW (`adamw_torch`) is already adequate; keep it.

New options implemented:
- `calibrate_bias.py`: adjusts a per-class additive bias on the logits on validation
  (coordinate ascent maximizing foreground mIoU), with an optional holdout to check
  generalization; generates `class_bias.json` for `eval_model.py --class-bias`.
- `--focused-crop-classes defect,corrosion,paint_peel` and `--focused-crop-prob`: crop
  focused on multiple rare classes (`--defect-crop-prob` is still accepted).
- `--aug strong_v3`: weaker photometric jitter and no hue (preserves color/texture to
  distinguish `corrosion` from `marine_growth`).
- `--loss weighted_focal_dice` and `--class-weights defect=3.5,corrosion=2.2,...` to
  adjust weights without changing code; `--oversample-repeats` for custom repeats.
- `--val-tta`, `--clean-train-eval`, `--scheduler constant/constant_with_warmup/
  cosine_with_min_lr`, `--min-lr-ratio`, and dropout flags.
- `epoch_metrics.csv` columns renamed to `*_pixel_accuracy`.

Suggested roadmap (always select by validation; test only at the end):
1. Without retraining: compare `eval_model.py --split val --tta none|hflip|hvflip` and
   `--image-size 576x1024`; run `calibrate_bias.py --holdout 0.25` and apply
   `--class-bias` on test only if the holdout improves.
2. Retrain A (loss/weights): `--loss weighted_ce_dice --dice-weight 0.5
   --class-weights defect=3.5,corrosion=2.2,marine_growth=0.55,over_board_valve=1.1,anode=1.0,bilge_keel=0.7
   --max-grad-norm 2.0`. Reduce the weights of valve/anode/bilge_keel (over-predicted) and
   increase defect/corrosion/marine_growth (under-recall).
3. Retrain B (data): best of A + `--aug strong_v3 --focused-crop-classes
   defect,corrosion,paint_peel --focused-crop-prob 0.5` and extra repeats of images
   with corrosion via `--oversample-repeats defect=6,corrosion=3,paint_peel=2`.
4. Retrain C (capacity/resolution): B1 ADE-512 at 384×672 or B0 at 512×896/576×1024
   (batch 1 × grad_accum 16 and/or `--grad-checkpointing` if VRAM runs out on the 8 GB GPU),
   evaluating at the corresponding resolution.
5. Calibrate the bias on the best validated checkpoint and report val/test.

Example commands:
```powershell
# Bias calibration on validation (with internal holdout)
python calibrate_bias.py --model-dir experiments/segformer/model --split val --tta hflip --holdout 0.25

# Evaluation with calibrated bias
python eval_model.py --split test --tta hflip --class-bias runs/calib_<timestamp>/class_bias.json

# Evaluation at higher resolution without retraining
python eval_model.py --split val --tta hflip --image-size 576x1024

# Retraining with combined loss and adjusted weights
python train.py --exp e_v3_ce_dice --loss weighted_ce_dice --dice-weight 0.5 --class-weights "defect=3.5,corrosion=2.2,marine_growth=0.55,over_board_valve=1.1,anode=1.0,bilge_keel=0.7" --max-grad-norm 2.0 --val-tta hflip --clean-train-eval 200
```

### Consolidated results of the 5-seed rounds (v3, v5, and v6)

All 5-seed rounds use the same base: SegFormer B0 ADE-512, `aug=strong_v3`,
`weighted_ce_dice` with `dice_weight=0.5`, AdamW (cosine + warmup, lr 1e-4), batch 4 ×
grad_accum 4, `--max-grad-norm 2.0`, checkpoint selection by validation **without TTA**, and
final evaluation with `hvflip` TTA (best TTA on validation and test across the 5 seeds of
v3; `none` was worse and `hflip` intermediate).

| Recipe | Resolution | Epochs | Val mIoU_fg | Test mIoU_fg | Test macro F1 | Pixel acc (test) | Models |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 baseline (5 seeds) | 384×672 | 52 | 0.532 ± 0.010 | 0.504 ± 0.015 | 0.667 ± 0.013 | 0.820 ± 0.007 | `experiments/v3_baseline/sXX/model` |
| v4 regularization (1 seed, discarded) | 384×672 | 52 | 0.541 | 0.499 (hflip) | 0.661 | 0.821 | `experiments/e_v4_reg_bilge/model` |
| v5 resolution (5 seeds) | 512×896 | 52 | 0.528 ± 0.008 | **0.511 ± 0.010** | 0.674 ± 0.010 | 0.821 ± 0.002 | `experiments/v5_res512/sXX/model` |
| v6 balanced (5 seeds) | 512×896 | 47 | 0.531 ± 0.014 | 0.510 ± 0.007 | 0.673 ± 0.005 | 0.821 ± 0.007 | `experiments/v6_balance/sXX/model` |

- The three rounds are statistically indistinguishable on test (paired t-test,
  p ≥ 0.23): v5 − v3 = +0.0066 ± 0.0127 (p ≈ 0.31; Wilcoxon p ≈ 0.44); v6 − v5 =
  −0.0010 ± 0.0095 (p ≈ 0.82); v6 − v3 = +0.0056 ± 0.0095 (p ≈ 0.26). v3 is the
  cheapest (~3.5 h/seed); v5 has the highest mean; v6 has the lowest variability
  (sd 0.007 in mIoU_fg and 0.005 in macro F1).
- v3 → v5: gains in `anode` (IoU 0.430 → 0.494), `defect` (0.192 → 0.212),
  `paint_peel` (0.364 → 0.380), and `marine_growth` (0.503 → 0.517); regression in
  `bilge_keel` (0.465 → 0.419).
- v5 → v6 (rebalancing): partially recovers `bilge_keel` (0.419 → 0.441) and
  improves `paint_peel` (0.380 → 0.393) and `corrosion` (0.298 → 0.304), but reduces
  `anode` (0.494 → 0.470), `defect` (0.212 → 0.205), and `over_board_valve` (0.554 → 0.543).
  From v3 to v6: `paint_peel` +0.029, `anode` +0.040, `defect` +0.013, `bilge_keel`
  −0.024.
- Persistent confusions in all three rounds: `defect` → `propeller` (45% of the lost
  recall) and `paint_peel`; `corrosion` → `marine_growth` (36%) and `ship_hull`;
  `paint_peel`/`bilge_keel` → `ship_hull`; `over_board_valve`/`anode` over-predicted.
- Training time per seed: ~3.5 h for v3 (384×672), 4.5 h for v5, and 4.8 h for v6
  (512×896, RTX 2070 SUPER 8 GB). Logs: `runs/e_v6_sXX_<timestamp>/` (with `val/` and
  `train_eval/`) and `runs/e_v6_sXX_test_<timestamp>/`.

### Commands of the 5-seed rounds (v3, v5, and v6)

Commands run in PowerShell, repeating for `s = 42..46`. Round 2 (v5) uses the same command
as Round 1, changing `--exp`/`--out-dir`, adding `--image-size 512x896`, and using
`--val-tta hvflip`. Round 3 (v6) keeps the v5 base and changes only the balancing:
`bilge_keel` from 0.7 → 1.0, `corrosion` and `defect` from 3.0 → 3.3,
`bilge_keel` in the focused crops (`defect,corrosion,bilge_keel`, prob 0.6), and repeats
`defect=6,corrosion=5,over_board_valve=2,anode=2,bilge_keel=3` (2,624 samples; 47 epochs
to keep the v5 step budget).

```powershell
# Round 1 (v3, 384x672)
python train.py --exp "e_v3_s$s" --out-dir "experiments/v3_baseline/s$s" --seed $s `
  --aug strong_v3 --loss weighted_ce_dice --dice-weight 0.5 `
  --class-weights "corrosion=3.0,defect=3.0,over_board_valve=1.6,anode=1.1,bilge_keel=0.7" `
  --focused-crop-classes defect,corrosion --focused-crop-prob 0.5 `
  --oversample-repeats "defect=6,corrosion=4,over_board_valve=2,anode=2,bilge_keel=2" `
  --batch-size 4 --grad-accum 4 --max-grad-norm 2.0 --epochs 52 `
  --val-tta none --clean-train-eval 200

# Round 2 (v5, 512x896): same command with
#   --exp "e_v5_s$s" --out-dir "experiments/v5_res512/s$s" --image-size 512x896 --val-tta hvflip

# Round 3 (v6, 512x896, balanced)
python train.py --exp "e_v6_s$s" --out-dir "experiments/v6_balance/s$s" --seed $s `
  --image-size 512x896 --aug strong_v3 --loss weighted_ce_dice --dice-weight 0.5 `
  --class-weights "corrosion=3.3,defect=3.3,over_board_valve=1.6,anode=1.1,bilge_keel=1.0" `
  --focused-crop-classes defect,corrosion,bilge_keel --focused-crop-prob 0.6 `
  --oversample-repeats "defect=6,corrosion=5,over_board_valve=2,anode=2,bilge_keel=3" `
  --batch-size 4 --grad-accum 4 --max-grad-norm 2.0 --epochs 47 `
  --val-tta hvflip --clean-train-eval 200
```

**Evaluation.** When `--val-tta` is given, `train.py` already saves the validation with TTA to
`runs/EXP_<timestamp>/val/`. Test was evaluated with:

```powershell
python eval_model.py --model-dir "experiments/<round>/s$s/model" --split test `
  --tta hvflip --name "e_<version>_s${s}_test"
```

The v3 values with `hvflip` TTA (Tables 4–6 of the report) were obtained by re-evaluating
the same models with `--tta hvflip`. In case of OOM at 512×896, use
`--batch-size 2 --grad-accum 8`. Consolidated statistics of the three rounds (per seed, per
class, and paired tests) are in `relatorio/dados/comparacao_v3_v5_v6.json`.

### File structure and artifacts

- `runs/EXP_TIMESTAMP/`: configuration, logs (`epoch_metrics.csv`, `eval_log.csv`),
  confusion matrices (CSV and PNG), per-class metrics, `summary.json`, `run_info.json`, and
  `val/`, `test/`, `train_eval/`, and `samples/` subfolders.
- `experiments/`: models and `train_config.json` per round and seed (`v3_baseline/sXX`,
  `v5_res512/sXX`, `v6_balance/sXX`) and single models of the v3/v4 recipes.
- `relatorio/dados/`: `v3_hvflip_5seeds.json` (evaluation of v3 with `hvflip` TTA, per
  seed) and `comparacao_v3_v5_v6.json` (statistics of the three rounds, per class and per
  seed).
- `relatorio/relatorio.tex`, `relatorio/relatorio_en.tex`, `relatorio/figuras/`, and
  `relatorio/gerar_figuras.py`: Portuguese and English report sources, figures, and the
  script that regenerates the figures from `runs/` and `relatorio/dados/`.

Other possible experiments, if time allows: weighted focal (`weighted_focal_dice`),
SegFormer B1 ADE-512 (batch 2 × 8 or `--grad-checkpointing`), EMA/SWA and ensembling of the
5 seeds' checkpoints, copy-paste of rare-class patches, Lovász-Softmax, CNN baselines
(U-Net MobileNetV2 / DeepLabV3+). The confusion matrix, figures, and statistical tests of
the rounds are detailed in [`relatorio/relatorio.tex`](relatorio/relatorio.tex) (Portuguese)
and [`relatorio/relatorio_en.tex`](relatorio/relatorio_en.tex) (English).

## LaTeX report

The consolidated project document (methodology, implementation, results per recipe, three
5-seed rounds — v3, v5, and v6 —, confusion analysis, and future work) is available in
**Portuguese** in [`relatorio/relatorio.tex`](relatorio/relatorio.tex) (PDF:
[`relatorio/relatorio.pdf`](relatorio/relatorio.pdf)) and in **English** in
[`relatorio/relatorio_en.tex`](relatorio/relatorio_en.tex) (PDF:
[`relatorio/relatorio_en.pdf`](relatorio/relatorio_en.pdf)), with figures in
`relatorio/figuras/` (regenerable with `python relatorio/gerar_figuras.py`). To compile in
Overleaf, upload the complete `relatorio/` folder (`.tex` file + `figuras/`) or copy the
content of the `.tex` file and upload the figures.

## References

* Waszak, M., Cardaillac, A., Elvesæter, B., Rødølen, F., Ludvigsen, M. (2023).
  *Semantic Segmentation in Underwater Ship Inspections: Benchmark and Data Set*.
  IEEE Journal of Oceanic Engineering, 48(2), 462–473.
* Globisch, T., Oehmcke, S. (2026). *AQUABENCH: Evaluating Vision Foundation Models
  for Underwater Segmentation*. ECCV Workshops.
