# Sweep results

Generated 2026-08-09 19:24:09.
Ablation subsample fraction: **30%** of the train split (val and test at full size).

## Baselines

| Task | Majority | HOG+LinearSVC | ResNet18 | EAR | Ours |
|------|----------|---------------|----------|-----|------|
| emotion | 0.2471 | 0.3709 | 0.5841 | n/a | 0.6344 |
| fatigue | 0.5450 | 0.4357 | 0.5290 | 0.6151 | 0.8165 |
| pain | 0.5385 | 0.9872 | 0.8974 | n/a | 0.9103 |

The `Ours` column is one seed. Across seeds:

| Task | Test accuracy | Macro-F1 | Shipped checkpoint |
|------|---------------|----------|--------------------|
| emotion | 0.6328 +/- 0.0027 | 0.5953 +/- 0.0093 | 0.6344 (+0.62 sd, seed 42) |
| fatigue | 0.6995 +/- 0.0807 | 0.6895 +/- 0.0845 | 0.8165 (+1.45 sd, seed 42) |
| pain | 0.8974 +/- 0.0377 | 0.8255 +/- 0.0329 | 0.9103 (+0.34 sd, seed 42) |

Run `python -m experiments.seed_variance` for the per-seed detail and for which baseline leads fail to clear the spread.

## Ablations (emotion)

| Run | Aug | Weights | Backbone | Val acc | Test acc | Macro-F1 | Disgust recall |
|-----|-----|---------|----------|---------|----------|----------|----------------|
| A | off | off | EmotionNet | 0.5371 | 0.5343 | 0.4784 | 0.1892 |
| B | on | off | EmotionNet | 0.5472 | 0.5548 | 0.4963 | 0.2072 |
| C | on | on | EmotionNet | 0.4641 | 0.4649 | 0.3801 | 0.3964 |
| D | on | on | ResNet18 | 0.4525 | 0.4604 | 0.3878 | 0.3964 |

## Multi-task vs separate

| Task | Separate | MultiTaskNet | Delta |
|------|----------|--------------|-------|
| emotion | 0.6344 | 0.5752 | -0.0592 |
| fatigue | 0.8165 | 0.5082 | -0.3083 |
| pain | 0.9103 | 0.9872 | +0.0769 |

## Calibration

| Model | ECE before | ECE after | T | Acc unchanged |
|-------|-----------|-----------|---|---------------|
| emotion | 0.0365 | 0.0244 | 1.098 | yes |
| fatigue | 0.1512 | 0.1243 | 2.082 | yes |
| pain | 0.0704 | 0.0616 | 0.441 | yes |

## Crop-padding sensitivity

| Padding | Accuracy |
|---------|----------|
| -0.2 | 0.3727 |
| -0.1 | 0.5620 |
| +0 | 0.6344 |
| +0.1 | 0.5913 |
| +0.2 | 0.5095 |
| +0.3 | 0.4422 |

Accuracy lost per 1.0 of crop mismatch: **too tight** 1.309, **too loose** 0.641.

The peak at +0 is an artifact of the method, not a recommendation: 0 means the test image is unmodified, and FER2013 crops already match training tightness. This curve does not name a `get_face_roi` padding -- it only says which direction of error is cheaper.

## Robustness

| Perturbation | emotion | fatigue | pain |
|---|---|---|---|
| brightness x0.7 | -0.0140 | -0.2070 | -0.0513 |
| brightness x1.3 | -0.0035 | -0.0685 | -0.0256 |
| contrast x0.7 | -0.0145 | +0.0400 | +0.0128 |
| contrast x1.3 | +0.0015 | -0.0585 | +0.0256 |
| rotation -15deg | -0.0510 | -0.1495 | -0.0513 |
| rotation +15deg | -0.0580 | -0.0200 | -0.1667 |
| blur sigma=1.5 | -0.2395 | -0.0655 | -0.0769 |

## Split integrity

- **emotion**: official FER2013 train/test partition; no subject ids exist, so subject overlap is unverifiable
- **fatigue**: subject-disjoint
- **pain**: subject-disjoint
