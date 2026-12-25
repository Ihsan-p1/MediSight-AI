# MediSight-AI

Real-time multi-modal facial analysis: emotion, drowsiness, and a pain proxy, from a webcam.

> Status: rebuilt and re-measured. The first numbers (65.91 % emotion,
> 99.97 % fatigue, 100 % pain) were produced with a leaked test split: `random_split` over
> video frames put near-duplicate frames of the same person in both train and test, so they
> measured memorisation, not generalisation. Split by person, the drowsiness network is right on
> 56.6 % of the frames of people it has never seen (all 28 people tested once; always answering
> "drowsy" gives 53.5 %). A simple measure of how open the eyes are gets 75.6 % on the same people
> when it may first read all of a person's frames, without labels, and 68.3 % with one fixed threshold
> for everybody. Emotion scores 0.6328 and the pain proxy 0.8974 on 78 images (means of 4 seeds). [`docs/REPORT.md`](docs/REPORT.md) explains
> what broke and how it was found; [`docs/UPGRADE.md`](docs/UPGRADE.md) tracks what remains.

---

## What it does

| Signal | Method | Input | Classes |
|--------|--------|-------|---------|
| Emotion | `EmotionNet` (custom CNN) | 48×48 grayscale | angry, disgust, fear, happy, neutral, sad, surprise |
| Drowsiness | `DrowsinessNet` (MobileNetV2) | 224×224 RGB | Drowsy, Non Drowsy |
| Pain (proxy) | `PainNet` (small CNN) | 48×48 grayscale | disgust, sadness, surprise |
| Drowsiness (temporal) | EAR + PERCLOS, no training data | face mesh | continuous |
| Multi-task *(optional)* | `MultiTaskNet`, one shared encoder, three heads | 224×224 RGB | 7 / 2 / 3 |

The EAR/PERCLOS track is the one to look at: its single-frame eye measure beat the network. PERCLOS
itself, the part over time, has not been scored. Fatigue is inherently
temporal: a frame of someone mid-blink looks identical to a frame of someone falling asleep, and
a per-frame classifier cannot tell the two apart. PERCLOS measures the fraction of a 30-second
window with the eyes closed, which is what the transportation-safety literature actually uses, and it
needs no training data at all. On the DDD test split its single-frame component, calibrated per
person, scores 0.7604 macro-F1 against `DrowsinessNet`'s 0.6895 ± 0.0845. Over all 28 people the gap
is wider, 0.7556 against 0.5584, with each person's level taken from all their frames (see [Every person tested once](#every-person-tested-once)). The CNN
is the weaker of the two.

---

## Setup

Use a virtualenv. This is not boilerplate advice: installing into a Python that already has
a recent tensorflow will break face detection, and it breaks it at *inference* time rather than at
import, which is the worst way for it to fail. See [Dependency constraints](#dependency-constraints)
below.

```bash
git clone https://github.com/Ihsan-p1/MediSight-AI.git
cd MediSight-AI

python -m venv .venv
.venv\Scripts\activate        # Windows;  source .venv/bin/activate on Linux/macOS

# CPU
pip install -r requirements.txt

# CUDA 12.4 (RTX 3050 etc.) -- install torch first, then the rest
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Run the tests. They need no dataset, no GPU and no checkpoints:

```bash
python -m unittest discover tests
```

Then check that face detection actually works, because the tests deliberately do not depend on it:

```bash
python -c "from medisight.face_detector import FaceDetector; FaceDetector(); print('mediapipe OK')"
```

### Dependency constraints

Two pins in `requirements.txt` are load-bearing and easy to break by accident:

- `mediapipe>=0.10,<0.10.30`. `medisight/face_detector.py` uses the legacy `mp.solutions` API, which was
  removed somewhere between 0.10.21 and 0.10.35. An earlier comment in this repo claimed the
  removal happened in 1.0; that was wrong, and upgrading past 0.10.30 breaks face detection
  outright.
- `protobuf>=4.25,<5`. mediapipe 0.10.x calls `MessageFactory.GetPrototype`, removed in
  protobuf 5.0. With protobuf ≥ 5 the module imports fine and then throws
  `AttributeError: 'SymbolDatabase' object has no attribute 'GetPrototype'` the first time a face
  is detected.

These two conflict with tensorflow ≥ 2.20 in the same interpreter. mediapipe imports tensorflow
at import time, and tensorflow 2.20+ ships protobuf 6.31 gencode that refuses to load under a 4.x
runtime. There is no protobuf version that satisfies both, so a global Python shared with a recent
tensorflow cannot run this project's face detection at all, hence the virtualenv. Installing
anything that pulls protobuf forward (`kaggle`, for one) into that env will reintroduce the break.

### Trained models

Checkpoints are not in git. The previously published ones are not recommended, they were
trained on the leaked split and their reported accuracy is not real. Retrain with `scripts/run_sweep.py`
(below), or download the old ones for reference only:
<https://drive.google.com/drive/folders/16frUJr765xFHeoHF9Zv8LZpxz71M1frU> → `checkpoints/`.

> A `.pth` file is executable input. `torch.load` unpickles, and unpickling runs whatever code
> the file contains, so dropping a checkpoint from any download into `checkpoints/` is equivalent
> to running a script from that source. Every load site in this repo passes `weights_only=True`,
> which restricts the loader to tensors and refuses pickled code. That default only became
> automatic in torch 2.6 and `requirements.txt` allows 2.2, so it is passed explicitly rather than
> relied on. If you add a load site, pass it there too.

---

## Data

```bash
python -m scripts.download_datasets      # needs ~/.kaggle/kaggle.json
python -m scripts.preprocess_data
```

`kaggle` is already in `requirements.txt`, so there is no separate install step.

`scripts/download_datasets.py` uses the Kaggle Python API, not the `kaggle` console script: pip's
launcher `.exe` hardcodes the interpreter it was installed against, so a `kaggle` installed under a
different Python fails with `Unable to create process`. Importing the package always runs in the
active interpreter.

> Check protobuf after any install that touches it. kaggle 1.7.4.5 coexists fine with
> protobuf 4.25.9, verified in this repo's venv, so the earlier blanket warning here was too
> strong. But some versions of it do pull protobuf forward, and past 5 face detection breaks by the
> mechanism under [Dependency constraints](#dependency-constraints). `pip show protobuf` after
> installing; re-pin with `pip install "protobuf>=4.25,<5"` if it moved.

Then validate the pipeline before training anything:

```bash
python -m scripts.train --model pain    --dry_run
python -m scripts.train --model fatigue --dry_run
```

Look for this line:

```
Subject-disjoint split: 28 subjects -> 20 train / 4 val / 4 test (28913/6351/6529 images)   # DDD
Subject-disjoint split: 98 subjects -> 68 train / 15 val / 15 test (354/78/78 images)       # CK+
```

If you instead see a `WARNING: parsed only N distinct subject ids` banner, `subject_of()` in
`medisight/dataset_loader.py` does not understand that dataset's filenames. Fix it before training, the
banner means the split has fallen back to random, which is exactly the bug that produced the old
99.97 %. Sample filenames are printed so you can write the pattern.

---

## Training

```bash
# One task
python -m scripts.train --model emotion --epochs 15 --class_weights

# Shared-backbone multi-task model
python -m scripts.train --multitask --epochs 15

# Everything: validation, baselines, ablations, final runs, calibration, analysis
python -m scripts.run_sweep
```

`scripts/run_sweep.py` is the overnight job. It is resumable, completed steps are recorded in
`results/sweep_state.json` and skipped on re-run, and it writes `docs/ABLATIONS.md` with every
table filled in. Rehearse the plumbing first with `python -m scripts.run_sweep --dry_run` (~2 min).

Useful flags: `--no_aug`, `--class_weights`, `--arch resnet18`, `--subsample 0.3`, `--dry_run`.

---

## Evaluation

```bash
python -m medisight.evaluate --model emotion --robustness   # per-class metrics, confusion matrix, error grid
python -m medisight.baselines --model fatigue               # majority / HOG+SVM / ResNet18 / EAR
python -m scripts.calibrate --model emotion               # temperature scaling, ECE, reliability diagram
python -m experiments.crop_sensitivity            # is padding=0.1 right?
python -m experiments.ear_threshold               # fit one global EAR threshold on val, score on test
python -m experiments.perclos_ratio               # fit the per-person closure ratio on val drivers
python -m experiments.benchmark_fps               # end-to-end throughput, per stage
```

---

## Demo

```bash
python -m scripts.demo                      # webcam
python -m scripts.demo --device cuda --width 1280 --height 720
python -m scripts.demo --ear-threshold 0.21 # fixed EAR threshold instead of auto-calibration
```

| Key | Action |
|-----|--------|
| Q | Quit |
| E / F / P | Toggle emotion / fatigue / pain |
| D | Toggle EAR + PERCLOS |
| C | Recalibrate EAR baseline (keep eyes open, then press) |

On startup the tracker spends ~60 frames learning your personal EAR baseline, then thresholds at
`DEFAULT_CLOSURE_RATIO × baseline`. This is not a nicety: across eight held-out DDD drivers the best
threshold spans 0.186 to 0.371, so a hardcoded value is wrong for somebody by construction, while the
*ratio* is stable at 0.902 ± 0.050. Calibrating with it scores 0.7604 macro-F1 against 0.6094 for
the best single global threshold. Keeping your eyes open during those 60 frames is part of the
measurement, not a courtesy, the ratio is fitted against an open-eye percentile, and a window
containing blinks lowers the baseline and the threshold with it. Press C if you change seat,
lighting or glasses.

---

## API

```python
from medisight.medisight_ai import MediSightAI
import cv2

medisight = MediSightAI(device='cuda')
results = medisight.process_frame(cv2.imread('face.jpg'))

print(results['emotion']['label'], results['emotion']['confidence'])
print(results['perclos']['perclos'], results['perclos']['drowsy'])
```

`process_frame` takes a BGR frame (OpenCV's native order) and converts internally. An earlier
version passed the BGR crop straight to `ToPILImage`, which reads it as RGB, so every deployed
prediction ran on channel-swapped input the models had never seen in training. Fixed.

---

## Results

Test accuracy on clean splits. Full tables, per-class metrics and the reasoning are in
[`docs/REPORT.md`](docs/REPORT.md) §4; regenerate with `python -m scripts.run_sweep && python -m experiments.seed_variance`.

| Task | Majority | HOG+SVM | ResNet18 | EAR (global) | EAR (per-person) | Ours |
|------|----------|---------|----------|--------------|------------------|------|
| Emotion (FER2013) | 0.2471 | 0.3709 | 0.5841 | n/a | n/a | **0.6344** |
| Fatigue (DDD), four people | 0.5450 | 0.4357 | 0.5290 | 0.6151 | 0.7628 | 0.8165 |
| Pain (CK+ proxy) | 0.5385 | **0.9872** | 0.8974 | n/a | n/a | 0.9103 |

The fatigue row covers four test people, and 0.8165 is the best of four seeds. Over all 28 people the
network scores 0.5655 and the eye measure 0.7556: see [Every person tested once](#every-person-tested-once).

The "Ours" column is the shipped checkpoint (seed 42). It is not the number to quote, because
retraining at seeds 1 to 3 shows how much of it is luck:

| Task | Test accuracy (4 seeds) | Macro-F1 (4 seeds) | Test set | 95 % CI on accuracy | Shipped |
|------|-------------------------|--------------------|----------|---------------------|---------|
| Emotion | 0.6328 ± 0.0027 | 0.5953 ± 0.0093 | 7178 | ±0.0111 | 0.6344 (+0.62 sd) |
| Fatigue | 0.6995 ± 0.0807 | 0.6895 ± 0.0845 | 6529 | ±0.0111 | 0.8165 (+1.45 sd) |
| Pain | 0.8974 ± 0.0377 | 0.8255 ± 0.0329 | **78** | **±0.0683** | 0.9103 (+0.34 sd) |

Seed spread and the confidence interval measure different things and neither replaces the other:
the first says how much the number moves if you retrain, the second how much it moves if you had
drawn a different test set of that size. For emotion and pain the interval is the wider of the two,
so test-set size is the limiting uncertainty, not seed choice.

### Every person tested once

Four test people are too few for drowsiness, so the 28 DDD people were dealt into seven groups of
four. Seven networks were trained, each tested on one group, choosing its epoch on another and
learning from the remaining 20 people. The eye measure was scored on the same 28 people, its one
constant fitted on the others and no label of the person scored used.

| Method | Accuracy, 41,793 frames | Macro-F1 | Mean over people (95 % interval) |
|--------|-------------------------|----------|----------------------------------|
| Eye measure, own level per person | **0.7556** | **0.7556** | 0.742 (0.676 to 0.804) |
| Eye measure, one fixed threshold (0.21) | 0.6827 | 0.6735 | 0.692 (0.618 to 0.762) |
| `DrowsinessNet`, seven trainings | 0.5655 | 0.5584 | 0.575 (0.506 to 0.647) |
| Always "drowsy" | 0.5347 | 0.3484 | 0.551 (0.483 to 0.622) |

- On accuracy the network cannot be told apart from always answering "drowsy": it leads by 0.024 per
  person, interval -0.076 to 0.125. (Its macro-F1 is higher because it uses both answers.)
- The eye measure beats the network for 20 of 28 people; averaged over all 28 it leads by 0.167
  (0.078 to 0.259). With the fixed threshold, which looks at nobody first, it still leads by 0.117
  (0.014 to 0.223).
- The intervals resample people, not frames. They treat people as independent, although the four of
  one round share a network, and they do not cover the noise of a single training.
- The leaked split, repeated with the same code and settings, scores **0.9998**. DDD is cut from the
  Real-Life Drowsiness Dataset, where participants
  [labelled each whole video themselves](https://arxiv.org/abs/1904.07312), so recognising the video
  is enough to be right.
- The four people of the table above get 0.574 of their frames right here, below all four earlier
  seeds. They are not easier than the other 24, who get 0.564. The training and validation people differ,
  and each group got one training instead of four; these causes have not been separated.
- The first row reads all frames of a person, without labels, before it judges one. A running system
  cannot. It is below half for 3 of 28 people (the network for 11), including the two who have only
  drowsy frames (0.30 and 0.44).

```bash
python -m experiments.person_folds      # eight trainings, about 2.7 h on an RTX 3050, resumable
python -m experiments.ear_by_person     # no GPU, a few minutes
python -m experiments.compare_people    # the intervals
```

### Three results worth stating plainly

- HOG + LinearSVC beats the pain CNN by 15 macro-F1 points, well outside the seed spread.
  With 354 training images, a 2000s-era descriptor is simply the better tool.
- The drowsiness CNN loses to a per-person EAR threshold. On the four people, macro-F1 0.6895 ± 0.0845 against
  0.7604 for one line of eye-aspect-ratio geometry with no training at all: 0.84 sd the wrong
  way, and the two accuracy intervals do not overlap (0.6882 to 0.7105 against 0.7523 to 0.7729). On
  those four it led every *global* EAR threshold. Over all 28 people it loses to those too: 0.5655
  against 0.6827 for the literature's 0.21.
- The fatigue model's score swings 18 accuracy points across seeds, and its validation accuracy
  does not predict its test accuracy. It is memorising drivers, not learning drowsiness. Use the
  PERCLOS track for that signal.

`MultiTaskNet` uses 2.72 M parameters against 5.89 M for the three separate models, a 54 %
reduction with one forward pass instead of three (`python medisight/models.py`). It costs accuracy on two of
three tasks (emotion −0.0592, fatigue −0.3083, pain +0.0769), so the separate models stay the
default.

### Benchmarks

Re-measured with `python -m experiments.benchmark_fps`. 1280×720 frames, RTX 3050 6 GB Laptop,
200 iterations on a cached frame so the number is pipeline cost rather than camera cost.

| Configuration | FPS | mean ms | p95 ms |
|---------------|-----|---------|--------|
| Full pipeline (3 models + face mesh + PERCLOS) | **15.3** | 65.4 | 79.1 |
| 3 models, no PERCLOS | 18.2 | 55.1 | 70.5 |
| Emotion only | 36.6 | 27.4 | 31.4 |
| Face detection only | 51.2 | 19.6 | 21.7 |

The previously published "~50 FPS" matches the detection-only row. It was never the full
pipeline. Running all three models costs 36 ms on top of detection. `DrowsinessNet` (MobileNetV2
at 224×224) is most of that, and the face mesh adds another 10 ms.

15 FPS is fine for the drowsiness signal, which integrates over a 30-second PERCLOS window, and
visibly choppy for a live demo. Drop `--no-pain` or run `--no-perclos` if you want smoothness over
completeness. A 30 FPS webcam is not the bottleneck here; the models are.

---

## Known limitations

- Pain is a proxy for a proxy. UNBC-McMaster requires a data agreement, so CK+ disgust /
  sadness / surprise stand in for pain on the basis of shared Action Units. CK+ expressions are
  also *posed*, not spontaneous. This is not a pain detector, and should not be described as one.
- No demographic metadata ships with FER2013 or CK+, so per-group accuracy cannot be measured.
  Inferring race or gender from face images to audit fairness would add a second, worse classifier
  and launder its errors as findings, so it is not done. Robustness to brightness / contrast /
  rotation / blur is reported instead, and it is not a substitute. See [`docs/UPGRADE.md`](docs/UPGRADE.md) §5.
- FER2013 labels are noisy: inter-annotator agreement is roughly 65 %, which is why the
  measured 0.6328 is close to the practical ceiling. FER2013 also ships no subject identifiers,
  so unlike DDD and CK+ its split cannot be verified subject-disjoint in either direction; the runs
  use the official train/test partition and say so.
- The drowsiness model does not generalise across people. 0.5655 over all 28 people against 0.5347
  for always answering "drowsy", 0.0807 standard deviation over four seeds on four people, 98.9 % training accuracy by epoch one, and −0.2070 accuracy under identical dimming that
  costs emotion −0.0140, which is
  exactly the night-driving case it would be deployed in.
- Crop padding (`0.1`) is validated only directionally. The sweep shows mismatch is costly and
  that cropping too tight costs about twice as much as too loose (1.309 vs 0.641 per unit), but the
  experiment cannot name the correct value. See [`docs/REPORT.md`](docs/REPORT.md) §4.5.
- No global EAR threshold suits everybody, and per-person calibration shipped with the wrong
  constant. Each of the eight held-out drivers has a different best threshold, from 0.186 to 0.371,
  a factor of two, so the best global choice (0.2145, 0.6094 macro-F1) is a compromise nobody
  wants. What *is* stable across drivers is the ratio of that threshold to the driver's own
  open-eye 75th-percentile EAR: 0.902, sd 0.050. `medisight/perclos.py` used 0.75 there, taken from a pooled
  fit that measures a different quantity, and at 0.6013 it bought nothing over the 0.6094 of not
  calibrating at all. With the ratio fitted on the validation drivers (0.9148) and applied to the
  four held-out test drivers, per-person calibration reaches 0.7604, +0.1510 over the best
  global threshold, and 88 % of the way to a per-driver oracle. The denominator matters as much as
  the ratio: fitting against *all* of a driver's frames rather than their open-eye ones gives 0.9455,
  which multiplied by the open-eye baseline the tracker measures sets thresholds ~3 % high and gives
  back 0.0294 of that gain. See [`docs/REPORT.md`](docs/REPORT.md) §3.1.
- The global comparison between EAR variants is a small effect, not a verdict on the formula.
  `0.75 × p75` (0.6094) edging out the literature 0.21 (0.5993) is +0.0097 per test driver
  (sd 0.0040); four subjects cannot take a sign test below p = 0.0625, the ordering flips on the
  validation drivers, and every candidate sits on the same rising slope so the largest wins by
  arithmetic. See [`docs/REPORT.md`](docs/REPORT.md) §4.3.
- The runtime calibration path is only partly measured. `medisight/perclos.py` estimates the percentile
  from ~60 frames rather than ~900; resampling 60 random open-eye frames per driver costs almost
  nothing (0.7605 ± 0.0039), but a real window is 60 *consecutive* frames, and that correlation needs
  a temporal recording per individual, which no split here provides. One of the four validation
  drivers is also weakly identified: C's curve is bimodal, and its ratio is 0.9502 or 0.802
  depending on whether macro-F1 or accuracy is maximised, so the sd 0.0288 on the fitted constant
  is a lower bound.
- An earlier version of this file reported the opposite, from an EAR baseline that sampled the
  first 3000 images of a class-and-subject-sorted split, one driver, not four. Fixed in
  `baselines.subsample_indices`, with a test. The bug is worth naming because it is the same
  category as the leaked split this project was rebuilt to remove.

## File structure

Four directories, split by what a file *is* rather than what it is about. `medisight/`
is imported; `scripts/` and `experiments/` are run; `tests/` is run by a test runner.
Anything imported by more than one caller belongs in `medisight/`, which is why
`medisight/baselines.py` and `medisight/evaluate.py` live there despite also having a `main()`.

```
medisight/                      the library -- imported, never a first argument to python
  medisight/models.py                     EmotionNet, DrowsinessNet, PainNet, MultiTaskNet
  medisight/perclos.py                    EAR + PERCLOS + per-person calibration
  medisight/dataset_loader.py             subject-disjoint splitting, class weights, round-robin loader
  medisight/face_detector.py              MediaPipe wrapper
  medisight/medisight_ai.py               unified inference pipeline
  medisight/evaluate.py                   per-class metrics, confusion matrix, error grids, robustness
  medisight/baselines.py                  majority / HOG+SVM / ResNet18 / EAR
  medisight/paths.py                      repository-anchored results/, figures/, checkpoints/

scripts/                        entry points -- python -m scripts.<name>
  scripts/train.py                      training, ablation flags, history logging
  scripts/demo.py                       real-time webcam demo
  scripts/calibrate.py                  temperature scaling, ECE, reliability diagrams
  scripts/run_sweep.py                  the whole Stage 3 batch, resumable
  scripts/download_datasets.py          Kaggle API fetch for the three datasets
  scripts/preprocess_data.py            unpack into the layout dataset_loader expects

experiments/                    one-off measurements -- python -m experiments.<name>
  crop_sensitivity.py           crop-tightness sweep
  seed_variance.py              mean +/- std across seeds, flags leads inside the spread
  ear_threshold.py              fits one global EAR threshold on val, scores it on test
  perclos_ratio.py              per-person closure ratio: fit on val drivers, score on test
  person_folds.py               every person tested once, and the leaked split repeated
  ear_by_person.py              the eye measure on all 28 people, without their labels
  compare_people.py             both methods person by person, with intervals
  benchmark_fps.py              end-to-end throughput with a per-stage breakdown

tests/test_medisight.py         78 tests, no dataset required
tests/test_person_folds.py      9 tests for the two per-person experiments
docs/REPORT.md                  what was measured, what broke, what it means
docs/UPGRADE.md                 progress tracker, results tables, decisions
docs/ABLATIONS.md               generated by scripts/run_sweep.py
results/*.json                  every number behind every table
results/figures/*.png           curves, error grids, reliability diagrams
```

Paths inside the code go through `medisight/paths.py`, which anchors them to the
repository rather than the working directory. A run started from anywhere writes to the
same `results/`; before, starting one from a subdirectory silently created a second
results tree that nobody would think to look in.

## License

MIT. See [`LICENSE`](LICENSE). Use, modify and redistribute freely, keeping the copyright
notice; no warranty.

That covers the code in this repository only. The datasets are not redistributed here and carry
their own terms. FER2013, DDD and CK+ each come from their own source under their own
licence, and CK+ in particular is released for non-commercial research use and requires
registration. `scripts/download_datasets.py` fetches them through the Kaggle API on your account, so those
terms are between you and the dataset owner. No trained checkpoint in this repo is covered by MIT
either, for the same reason: a model carries the licence of the data it was trained on.
