# MediSight-AI setup, training and API guide

This guide holds the install steps, training and evaluation commands, webcam controls, Python API, throughput benchmarks and repository layout. For the main results and limitations, see [README.md](README.md) and [docs/REPORT.md](docs/REPORT.md).

## Installation

Use a dedicated virtual environment (developed and tested on Python 3.10.11).

```bash
git clone https://github.com/Ihsan-p1/MediSight-AI.git
cd MediSight-AI

python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate

# CPU
pip install -r requirements.txt

# CUDA 12.4 (RTX 3050 and similar): install typing-extensions from PyPI first,
# because older pip (e.g. 23.0.1) rejects the cu124 typing-extensions wheel name
# and cannot build its sdist from that index
pip install typing-extensions
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Verify the install without downloading any dataset or checkpoints:

```bash
python -m unittest discover tests
python -c "from medisight.face_detector import FaceDetector; FaceDetector(); print('mediapipe OK')"
```

### Dependency constraints

Two version pins in `requirements.txt` are required:

- `mediapipe>=0.10,<0.10.30`: `medisight/face_detector.py` uses the legacy `mp.solutions` API, which was removed between 0.10.21 and 0.10.35.
- `protobuf>=4.25,<5`: MediaPipe 0.10.21 declares `protobuf>=4.25.3,<5`, and protobuf 5+ breaks MediaPipe 0.10.x.

Because MediaPipe imports TensorFlow at import time and TensorFlow 2.20+ requires protobuf 6.x gencode, sharing a global Python with TensorFlow 2.20+ breaks face detection at import time. Installing a package that upgrades `protobuf` will also break it; check `pip show protobuf` after extra installs and re-pin with `pip install "protobuf>=4.25,<5"` if it moved.

### Trained checkpoints

Checkpoints are not committed to git. Retrain from scratch with the commands below. The earlier published checkpoints were trained on the leaked split and are kept for reference only: <https://drive.google.com/drive/folders/16frUJr765xFHeoHF9Zv8LZpxz71M1frU> (placed under `checkpoints/`). Trained weights carry their dataset's licence (CK+ is non-commercial research only) and are not covered by MIT.

A `.pth` file uses pickle and can execute arbitrary code when loaded without restrictions. Every load site in this repo passes `weights_only=True` explicitly so PyTorch 2.2+ refuses pickled code.

## Datasets

`kaggle` is listed in `requirements.txt` and requires `~/.kaggle/kaggle.json`. `scripts/download_datasets.py` imports the Kaggle Python API directly instead of calling the `kaggle` console script.

```bash
python -m scripts.download_datasets
python -m scripts.preprocess_data
```

Verify that subject-disjoint splitting parses filenames before training:

```bash
python -m scripts.train --model pain --dry_run
python -m scripts.train --model fatigue --dry_run
```

Expected output:

```text
Subject-disjoint split: 28 subjects -> 20 train / 4 val / 4 test (28913/6351/6529 images)   # DDD
Subject-disjoint split: 98 subjects -> 68 train / 15 val / 15 test (354/78/78 images)       # CK+
```

If a `WARNING: parsed only N distinct subject ids` banner appears, `subject_of()` in `medisight/dataset_loader.py` did not match the filenames and fell back to a random split. Fix the pattern before training.

## Training and evaluation

```bash
# Single task (shipped emotion config has no --class_weights; pass --class_weights for pain)
python -m scripts.train --model emotion --epochs 15

# Shared-backbone multi-task model
python -m scripts.train --multitask --epochs 15

# Full suite: validation, baselines, ablations, seed-42 final runs, calibration, analysis (resumable)
python -m scripts.run_sweep
```

`scripts/run_sweep.py` records completed steps in `results/sweep_state.json` and updates `docs/ABLATIONS.md` (note: an older `sweep_state.json` from before `-m scripts.*` invocations will re-run all steps unless skipped). A rehearsal run (`python -m scripts.run_sweep --dry_run`) isolates its outputs to `*_dryrun` checkpoints and results, `results/sweep_state_dryrun.json` and `results/ABLATIONS_dryrun.md`, leaving real checkpoints, results and `docs/ABLATIONS.md` untouched (the baselines stage still evaluates full test sets and 1-epoch ResNet18).

Common training flags: `--no_aug`, `--class_weights`, `--arch resnet18`, `--subsample 0.3`, `--seed 1`, `--dry_run`.

### Evaluation and experiments

```bash
# All-28-driver drowsiness evaluation
python -m experiments.person_folds      # 7 person-disjoint folds + 1 repeated random split (~2.7 h on RTX 3050, resumable)
python -m experiments.ear_by_person     # CPU, a few minutes
python -m experiments.compare_people    # bootstrap confidence intervals

# Four-seed summary (requires training seeds 1, 2, 3 and 42 per task first)
python -m experiments.seed_variance

# Other measurements
python -m medisight.evaluate --model emotion --robustness
python -m medisight.baselines --model fatigue
python -m scripts.calibrate --model emotion
python -m experiments.crop_sensitivity
python -m experiments.ear_threshold --limit 999999   # omit --limit only for a 3,000-frame smoke check (overwrites results/)
python -m experiments.perclos_ratio
python -m experiments.benchmark_fps
```

## Webcam demo

Run from the repository root with trained checkpoints in `checkpoints/`. Without checkpoints, `MediSightAI` prints a warning and runs untrained random CNN weights (which still print labels and confidences).

```bash
python -m scripts.demo
python -m scripts.demo --device cuda --width 1280 --height 720
python -m scripts.demo --ear-threshold 0.21
```

Optional flags to disable individual tracks: `--no-emotion`, `--no-fatigue`, `--no-pain`, `--no-perclos`, `--perclos-window 30`.

| Key | Action |
|---|---|
| `Q` | Quit |
| `E` / `F` / `P` | Toggle emotion / fatigue / pain CNN |
| `D` | Toggle EAR + PERCLOS |
| `C` | Recalibrate EAR baseline (keep eyes open, then press) |

When `--ear-threshold` is omitted, the tracker takes the 75th percentile of the first 60 detected face frames as your EAR baseline and sets the closure threshold to `0.9148 × baseline` (`DEFAULT_CLOSURE_RATIO`, fitted on four validation drivers). Keep your eyes open during startup and press `C` if lighting, glasses or seating changes.

## Python API

Run from the repository root with trained checkpoints in `checkpoints/`.

```python
import cv2
from medisight.medisight_ai import MediSightAI

medisight = MediSightAI(device="cuda")
results = medisight.process_frame(cv2.imread("face.jpg"))

if results["face_detected"]:
    print(results["emotion"]["label"], results["emotion"]["confidence"])
    if results["perclos"] is not None:
        # Single still images give instantaneous EAR; perclos["drowsy"] requires
        # continuous video frames after the 60-frame startup calibration window.
        print(results["perclos"]["ear"])
```

`process_frame` accepts an OpenCV BGR frame and converts to RGB internally.

## Throughput benchmarks

Measured with `python -m experiments.benchmark_fps` on an RTX 3050 6 GB Laptop GPU, 1280×720, 200 iterations on a cached frame:

| Configuration | FPS | Mean ms | p95 ms |
|---|---|---|---|
| Full pipeline (3 models + face mesh + PERCLOS) | **15.3** | 65.4 | 79.1 |
| 3 models, no PERCLOS | 18.2 | 55.1 | 70.5 |
| Emotion only | 36.6 | 27.3 | 31.4 |
| Face detection only | 51.2 | 19.5 | 21.7 |

Pass `--no-fatigue` (the heaviest CNN, which also lost to EAR), `--no-pain`, or `--no-perclos` if you want smoother live video over running every track.

## Repository layout

`medisight/` is the imported library; `scripts/` and `experiments/` are run with `python -m`; `tests/` runs under `unittest`. Output paths are anchored to the repository root in `medisight/paths.py`.

```text
medisight/
  models.py               EmotionNet, DrowsinessNet, PainNet, MultiTaskNet
  perclos.py              Eye Aspect Ratio (EAR) + PERCLOS + per-person calibration
  dataset_loader.py       subject-disjoint splitting, class weights, loaders
  face_detector.py        MediaPipe face detection and mesh wrapper
  medisight_ai.py         unified inference pipeline
  evaluate.py             per-class metrics, confusion matrices, robustness
  baselines.py            majority, HOG + LinearSVC, ResNet18, EAR
  paths.py                repository-anchored paths for results and checkpoints

scripts/
  train.py                training and ablation flags
  demo.py                 real-time webcam demo
  calibrate.py            temperature scaling, Expected Calibration Error (ECE), reliability diagrams
  run_sweep.py            resumable full sweep
  download_datasets.py    Kaggle API fetch
  preprocess_data.py      dataset unpacking

experiments/
  person_folds.py         7-fold all-28-driver evaluation + repeated leaky split
  ear_by_person.py        per-person and fixed-threshold EAR on all 28 drivers
  compare_people.py       person-level comparisons and 95% intervals
  seed_variance.py        multi-seed mean/std and Wilson intervals
  crop_sensitivity.py     face crop padding sweep
  ear_threshold.py        global EAR threshold fit
  perclos_ratio.py        per-person closure ratio fit
  benchmark_fps.py        end-to-end throughput breakdown

tests/                    93 unit tests (no dataset or GPU required)
docs/                     REPORT.md, UPGRADE.md, ABLATIONS.md
results/                  JSON metrics and plots backing every table
```
