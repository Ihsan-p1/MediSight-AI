# MediSight-AI

Real-time multi-modal facial analysis: emotion, drowsiness, and a pain proxy, from a webcam.

> **Status: under reconstruction.** Every accuracy figure in this README is `_pending_`.
> The previously published numbers (65.91 % emotion, 99.97 % fatigue, 100 % pain) were produced
> with a **leaked test split** — `random_split` over video frames put near-duplicate frames of the
> same person in both train and test — so they measured memorisation, not generalisation. They
> have been removed rather than restated. `UPGRADE.md` tracks what is being fixed, what has been
> verified, and which numbers are still outstanding.

---

## What it does

| Signal | Method | Input | Classes |
|--------|--------|-------|---------|
| Emotion | `EmotionNet` (custom CNN) | 48×48 grayscale | angry, disgust, fear, happy, neutral, sad, surprise |
| Drowsiness | `DrowsinessNet` (MobileNetV2) | 224×224 RGB | Drowsy, Non Drowsy |
| Pain (proxy) | `PainNet` (small CNN) | 48×48 grayscale | disgust, sadness, surprise |
| **Drowsiness (temporal)** | **EAR + PERCLOS — no training data** | face mesh | continuous |
| Multi-task *(optional)* | `MultiTaskNet` — one shared encoder, three heads | 224×224 RGB | 7 / 2 / 3 |

The EAR/PERCLOS track is the one to look at. Fatigue is inherently temporal — a frame of someone
mid-blink is identical to a frame of someone falling asleep — and a per-frame classifier cannot
represent that distinction. PERCLOS measures the fraction of a 30-second window with the eyes
closed, which is what the transportation-safety literature actually uses, and it needs no training
data at all.

---

## Setup

```bash
git clone https://github.com/Ihsan-p1/MediSight-AI.git
cd MediSight-AI

# CPU
pip install -r requirements.txt

# CUDA 12.4 (RTX 3050 etc.) -- install torch first, then the rest
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Run the tests. They need no dataset, no GPU and no checkpoints:

```bash
python test_medisight.py
```

### Trained models

Checkpoints are not in git. The previously published ones are **not recommended** — they were
trained on the leaked split and their reported accuracy is not real. Retrain with `run_sweep.py`
(below), or download the old ones for reference only:
<https://drive.google.com/drive/folders/16frUJr765xFHeoHF9Zv8LZpxz71M1frU> → `checkpoints/`.

---

## Data

```bash
python download_datasets.py      # needs ~/.kaggle/kaggle.json
python preprocess_data.py
```

Then **validate the pipeline before training anything**:

```bash
python train.py --model pain    --dry_run
python train.py --model fatigue --dry_run
```

Look for this line:

```
Subject-disjoint split: 37 subjects -> 25 train / 6 val / 6 test
```

If you instead see a `WARNING: parsed only N distinct subject ids` banner, `subject_of()` in
`dataset_loader.py` does not understand that dataset's filenames. **Fix it before training** — the
banner means the split has fallen back to random, which is exactly the bug that produced the old
99.97 %. Sample filenames are printed so you can write the pattern.

---

## Training

```bash
# One task
python train.py --model emotion --epochs 15 --class_weights

# Shared-backbone multi-task model
python train.py --multitask --epochs 15

# Everything: validation, baselines, ablations, final runs, calibration, analysis
python run_sweep.py
```

`run_sweep.py` is the overnight job. It is resumable — completed steps are recorded in
`results/sweep_state.json` and skipped on re-run — and it writes `results/ABLATIONS.md` with every
table filled in. Rehearse the plumbing first with `python run_sweep.py --dry_run` (~2 min).

Useful flags: `--no_aug`, `--class_weights`, `--arch resnet18`, `--subsample 0.3`, `--dry_run`.

---

## Evaluation

```bash
python evaluate.py --model emotion --robustness   # per-class metrics, confusion matrix, error grid
python baselines.py --model fatigue               # majority / HOG+SVM / ResNet18 / EAR
python calibrate.py --model emotion               # temperature scaling, ECE, reliability diagram
python experiments/crop_sensitivity.py            # is padding=0.1 right?
```

---

## Demo

```bash
python demo.py                      # webcam
python demo.py --device cuda --width 1280 --height 720
python demo.py --ear-threshold 0.21 # fixed EAR threshold instead of auto-calibration
```

| Key | Action |
|-----|--------|
| Q | Quit |
| E / F / P | Toggle emotion / fatigue / pain |
| D | Toggle EAR + PERCLOS |
| C | Recalibrate EAR baseline (keep eyes open, then press) |

On startup the tracker spends ~60 frames learning your personal open-eye EAR baseline. Baseline
EAR varies a lot between people — eye shape, glasses, camera angle — so a hardcoded threshold is
wrong for somebody by construction. Press **C** if you change seat, lighting or glasses.

---

## API

```python
from medisight_ai import MediSightAI
import cv2

medisight = MediSightAI(device='cuda')
results = medisight.process_frame(cv2.imread('face.jpg'))

print(results['emotion']['label'], results['emotion']['confidence'])
print(results['perclos']['perclos'], results['perclos']['drowsy'])
```

`process_frame` takes a **BGR** frame (OpenCV's native order) and converts internally. An earlier
version passed the BGR crop straight to `ToPILImage`, which reads it as RGB — so every deployed
prediction ran on channel-swapped input the models had never seen in training. Fixed.

---

## Results

All `_pending_`. Filled in from `results/ABLATIONS.md` once Stage 3 has run. See `UPGRADE.md` for
the full set of tables and their current state.

| Task | Majority | HOG+SVM | ResNet18 | EAR | Ours |
|------|----------|---------|----------|-----|------|
| Emotion (FER2013) | _pending_ | _pending_ | _pending_ | n/a | _pending_ |
| Fatigue (DDD) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Pain (CK+ proxy) | _pending_ | _pending_ | _pending_ | n/a | _pending_ |

One number **is** measured, because it needs no data: `MultiTaskNet` uses **2.72 M parameters**
against **5.89 M** for the three separate models, a 54 % reduction, with one forward pass instead
of three. Whether that costs accuracy is exactly what the ablation is for. Reproduce with
`python models.py`.

### Benchmarks

Previously published as ~50 FPS on an RTX 3050. Not re-measured since the pipeline changed
(PERCLOS adds a face-mesh pass; the BGR fix adds one `cvtColor` on a small crop). Treat as
`_pending_`.

---

## Known limitations

- **Pain is a proxy for a proxy.** UNBC-McMaster requires a data agreement, so CK+ disgust /
  sadness / surprise stand in for pain on the basis of shared Action Units. CK+ expressions are
  also *posed*, not spontaneous. This is not a pain detector, and should not be described as one.
- **No demographic metadata** ships with FER2013 or CK+, so per-group accuracy cannot be measured.
  Inferring race or gender from face images to audit fairness would add a second, worse classifier
  and launder its errors as findings, so it is not done. Robustness to brightness / contrast /
  rotation / blur is reported instead, and it is not a substitute. See `UPGRADE.md` §5.
- **FER2013 labels are noisy** — inter-annotator agreement is roughly 65 %, which is why ~66 %
  accuracy is close to the practical ceiling.
- **Crop padding (`0.1`) is unvalidated** against training-time crop tightness.
  `experiments/crop_sensitivity.py` exists to settle it; it has not been run on real data yet.

## File structure

```
UPGRADE.md                      progress tracker, results tables, decisions
models.py                       EmotionNet, DrowsinessNet, PainNet, MultiTaskNet
perclos.py                      EAR + PERCLOS + per-person calibration
dataset_loader.py               subject-disjoint splitting, class weights, round-robin loader
face_detector.py                MediaPipe wrapper
medisight_ai.py                 unified inference pipeline
demo.py                         real-time webcam demo
train.py                        training, ablation flags, history logging
evaluate.py                     per-class metrics, confusion matrix, error grids, robustness
baselines.py                    majority / HOG+SVM / ResNet18 / EAR
calibrate.py                    temperature scaling, ECE, reliability diagrams
run_sweep.py                    the whole Stage 3 batch, resumable
experiments/crop_sensitivity.py crop-tightness sweep
test_medisight.py               61 tests, no dataset required
```

## License

Educational and research use.
