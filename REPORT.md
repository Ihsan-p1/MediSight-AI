# MediSight-AI: Project Report

> **Status.** This report is mid-revision. Every quantitative claim it used to make was invalid,
> and rather than restate the numbers with a caveat they have been removed and marked `_pending_`.
> `UPGRADE.md` is the live tracker: what is fixed, what is verified, what is still owed.

---

## 1. Summary

MediSight-AI performs real-time facial analysis from a webcam across three learned signals —
emotion (7-class), drowsiness (binary) and a pain proxy (3-class) — plus one classical,
training-free temporal signal, PERCLOS.

The interesting content of this project is no longer the accuracy figures. It is what happened
when the figures were checked.

## 2. What went wrong, and how it was found

### 2.1 The test set was leaking

`dataset_loader.py` split DDD and CK+ with `random_split` over an `ImageFolder`. DDD is **video
frames**. Consecutive frames of the same driver are near-identical, so a random split placed
near-duplicates of every test image into the training set. The model was scored on images it had
effectively already seen.

That is the whole explanation for **99.97 % "accuracy"** on drowsiness and **100 %** on pain. Those
numbers were real measurements of the wrong quantity.

**Fix.** `subject_of()` parses a subject identifier from each filename, and the split assigns whole
subjects to train / val / test — so no person appears in more than one split. When parsing fails
the code prints a loud banner, falls back to a random split, and marks the run `split_is_clean:
false` so the leak cannot silently propagate into a results table.

```
Subject-disjoint split: 37 subjects -> 25 train / 6 val / 6 test
```

Disjointness is asserted in `_group_split` and tested in `test_medisight.py`.

### 2.2 Every deployed prediction ran on channel-swapped input

`get_face_roi` returns a **BGR** crop (OpenCV's order). It was passed directly to
`transforms.ToPILImage()`, which interprets a three-channel array as **RGB** and does not check.
Training loaded images through PIL, i.e. RGB. So the deployed models saw red and blue swapped
relative to everything they were trained on — worst for the fatigue model, the only one that keeps
all three channels.

**Fix.** One `cv2.cvtColor` in `process_frame`, before any model touches the crop. A test asserts
it is still there.

### 2.3 The install was broken

`requirements.txt` pinned `torch==2.6.0+cu124` with no `--index-url`. Those `+cu124` local-version
tags do not exist on PyPI, so `pip install -r requirements.txt` failed outright for anyone who
cloned the repository.

### 2.4 The most useful signal was computed and thrown away

The 478-point face mesh was extracted every frame, stored in the results dict, and never read.

## 3. What was added

### 3.1 PERCLOS — the fatigue model that needed no training data

Drowsiness is temporal. A single frame of a blink and a single frame of someone falling asleep are
the same image; the difference is duration. A per-frame classifier is structurally incapable of
telling them apart, which makes `DrowsinessNet`'s architecture a poor fit for its task regardless
of how well it scores.

`perclos.py` implements Eye Aspect Ratio (Soukupová & Čech, 2016) over the face mesh:

```
EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2‖p1−p4‖)
```

and PERCLOS, the fraction of a rolling 30-second window below a closure threshold.

**A correctness trap worth recording.** `get_landmarks` returns coordinates normalized as
`(x/w, y/h)`. EAR is a ratio of vertical to horizontal distances. On a 1280×720 frame, normalized
space is stretched 16:9, so computing the ratio in normalized coordinates skews EAR by roughly that
factor — and the error *changes with camera resolution*, meaning a threshold tuned at 640×480 is
quietly wrong at 720p. The implementation multiplies by `(w, h)` first, and a test asserts that the
same face at two resolutions yields the same EAR, so the guard cannot be removed silently.

**Per-person calibration.** Baseline EAR varies substantially between people. A fixed 0.21 is
wrong for someone by construction: a narrow-eyed person reads as permanently drowsy, a wide-eyed
one never triggers. The tracker learns each person's open-eye baseline over ~60 frames (75th
percentile, so a blink during calibration does not poison it) and sets
`threshold = 0.75 × baseline`. The fixed-threshold variant is still evaluated head-to-head so the
choice is defended with a number rather than an assertion.

### 3.2 A shared representation — making "multi-modal" true

The system was described as multi-modal but was three independent classifiers sharing a face
detector: no shared representation, no fusion. `MultiTaskNet` is one MobileNetV2 encoder with three
heads (7 / 2 / 3), trained with round-robin batches — each batch drawn from one dataset, updating
the shared encoder and that task's head.

Measured, and needing no dataset: **2.72 M parameters against 5.89 M** for the three separate
models — a 54 % reduction — with one forward pass replacing three.

**Stated risk.** Everything is standardised to 224×224 RGB, so FER2013 is upsampled 4.7× from
48×48. That may cost emotion accuracy relative to the native-resolution model. If it does, that is
a finding, it stays in the table, and the separate models remain the shipped default.

### 3.3 Baselines and ablations

Four baselines, all on the same subject-disjoint test split: majority class, HOG + LinearSVC,
fine-tuned ResNet18, and — for drowsiness — a plain EAR threshold. The ResNet18 row is the honest
test of whether the hand-rolled `EmotionNet` earns its place; the EAR row is the honest test of
whether `DrowsinessNet` beats classical geometry. Both go in the report whichever way they fall.

The ablation grid isolates augmentation, class weighting and pretraining.

### 3.4 Calibration

The demo prints "Drowsy 99.7 %". A softmax output is not a probability, and neural networks are
systematically overconfident (Guo et al., 2017). For an interface that invites a user to act on the
number, that is an ethical issue as much as a technical one.

`calibrate.py` fits a single temperature scalar on the validation set by LBFGS and reports Expected
Calibration Error before and after, with a reliability diagram. Because dividing logits by a
positive scalar is monotonic, no prediction can change — calibration costs exactly zero accuracy,
and a test asserts it.

## 4. Results

`_pending_`. See `UPGRADE.md` §4 for the full set of tables. They are populated by `run_sweep.py`,
which has been written and rehearsed end-to-end against a synthetic dataset but not yet run against
the real one.

What **is** established:

| Claim | Status |
|-------|--------|
| MultiTaskNet parameter reduction (5.89 M → 2.72 M) | Measured |
| Subject-disjoint splitting produces disjoint splits | Tested |
| EAR is invariant to frame aspect ratio | Tested |
| PERCLOS of an all-closed window is 1.0 | Tested |
| Temperature scaling reduces ECE and preserves argmax | Tested |
| Gradients from any task reach the shared encoder | Tested |
| Rare classes receive larger loss weights | Tested |
| Any accuracy figure | **Pending** |

61 tests, all passing, none requiring a dataset: `python test_medisight.py`.

## 5. Limitations

**Pain is a proxy for a proxy.** UNBC-McMaster requires a data agreement, so CK+ disgust / sadness
/ surprise stand in on the basis of shared Action Units. CK+ expressions are additionally *posed*
rather than spontaneous. This is not a pain detector and must not be presented as one.

**Fairness cannot be measured on this data.** FER2013 and CK+ carry no demographic metadata.
Inferring race or gender from face images in order to audit fairness would introduce a second,
less reliable classifier and present its errors as findings, so it is not done. What is documented
instead: FER2013's known skew (web-scraped, 2013, largely Western/adult/frontal/well-lit, ~65 %
inter-annotator agreement) and CK+'s (123 subjects, lab-controlled, posed). Robustness to
brightness, contrast, rotation and blur is reported as a stand-in for *deployment-condition*
variation only — it is not a fairness result.

**Crop padding is still a guess.** `get_face_roi(padding=0.1)` was never validated against
training-time crop tightness. `experiments/crop_sensitivity.py` produces the curve that settles it.

## 6. Next

Stage 0 (pipeline validation, ~15 min) and Stage 3 (the training sweep, one overnight job) both
require the datasets and a GPU. Ordering, estimates and the resumable runner are in `UPGRADE.md`
§3 and §7. A hosted demo is deliberately last.

## 7. Repository

<https://github.com/Ihsan-p1/MediSight-AI>
