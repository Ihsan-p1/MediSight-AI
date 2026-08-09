# Sweep results

Generated 2026-08-09 11:01:26.
Ablation subsample fraction: **30%** of the train split (val and test at full size).

## Baselines

| Task | Majority | HOG+LinearSVC | ResNet18 | EAR | Ours |
|------|----------|---------------|----------|-----|------|
| emotion | 0.2471 | 0.3566 | 0.5841 | n/a | 0.6098 |
| fatigue | 0.5450 | 0.6189 | 0.5290 | 0.5420 | 0.6542 |
| pain | 0.5385 | 0.9872 | 0.8974 | n/a | 0.9103 |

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
| emotion | 0.6098 | 0.5752 | -0.0346 |
| fatigue | 0.6542 | 0.5082 | -0.1460 |
| pain | 0.9103 | 0.9872 | +0.0769 |

## Calibration

| Model | ECE before | ECE after | T | Acc unchanged |
|-------|-----------|-----------|---|---------------|
| emotion | 0.0298 | 0.0208 | 1.068 | yes |
| fatigue | 0.2832 | 0.1798 | 2.593 | yes |
| pain | 0.0704 | 0.0616 | 0.441 | yes |

## Crop-padding sensitivity

| Padding | Accuracy |
|---------|----------|
| -0.2 | 0.3009 |
| -0.1 | 0.5109 |
| +0 | 0.6098 |
| +0.1 | 0.5577 |
| +0.2 | 0.4682 |
| +0.3 | 0.3975 |

Accuracy lost per 1.0 of crop mismatch: **too tight** 1.544, **too loose** 0.708.

The peak at +0 is an artifact of the method, not a recommendation: 0 means the test image is unmodified, and FER2013 crops already match training tightness. This curve does not name a `get_face_roi` padding -- it only says which direction of error is cheaper.

## Robustness

| Perturbation | emotion | fatigue | pain |
|---|---|---|---|
| brightness x0.7 | -0.0605 | -0.1645 | -0.0385 |
| brightness x1.3 | -0.0120 | +0.1120 | -0.0897 |
| contrast x0.7 | +0.0000 | -0.0555 | +0.0128 |
| contrast x1.3 | -0.0065 | +0.0665 | +0.0256 |
| rotation -15deg | -0.0540 | -0.1260 | -0.0513 |
| rotation +15deg | -0.0440 | +0.1140 | -0.1667 |
| blur sigma=1.5 | -0.1935 | -0.0160 | -0.0769 |

## Split integrity

- **emotion**: official FER2013 train/test partition; no subject ids exist, so subject overlap is unverifiable
- **fatigue**: subject-disjoint
- **pain**: subject-disjoint
