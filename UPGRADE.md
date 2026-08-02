# MediSight-AI — Upgrade Tracker

Audit trail for the depth pass. Every claim here is either **measured** (a number, with the
command that produced it) or **pending** (no number, and no pretending otherwise).

**Rule for this document: a table cell is never filled with a guess.** `_pending_` means the run
has not happened. If you see a number, it came out of a script in this repo.

---

## 0. Starting position (corrected)

The plan for this round assumed a completed "Round 1" correctness pass. **It was not present on
this branch.** `claude/medisight-depth-validation-kzn5b5` was byte-identical to `main` at commit
`a71b467`. Verified absent: `subject_of()`, subject-disjoint splitting, `evaluate.py`,
`test_medisight.py`, per-class metrics. Verified still broken: `random_split` on DDD/CK+
(`dataset_loader.py:77,102`), BGR frames fed to `ToPILImage` (`medisight_ai.py:187,210,233`),
uninstallable `requirements.txt`, README quoting the leaked 65.91 / 99.97 / 100 %.

So this round does both jobs: it restores the correctness floor *and* adds the depth work. The
five critiques below are unchanged; the status column reflects reality, not the plan's assumption.

---

## 1. The critiques

| # | Critique | Status |
|---|----------|--------|
| C1 | **"Multi-modal" is a lie.** Three independent classifiers sharing a face detector. No shared representation, no fusion. | Addressed in code — `MultiTaskNet` (shared MobileNetV2 encoder, 3 heads) + round-robin loader. Shape-verified on CPU. Accuracy vs. separate models `_pending_` (Stage 3). |
| C2 | **Fatigue is temporal, modelled per-frame.** The 478-point mesh — the standard drowsiness signal — is computed and thrown away. | Addressed in code — `perclos.py` (EAR + PERCLOS + per-person calibration), wired into `MediSightAI` and `demo.py`. Head-to-head vs. `DrowsinessNet` `_pending_` (needs DDD). |
| C3 | **No baselines.** 66 % compared to what? | Addressed in code — `baselines.py` (majority, HOG+LinearSVC, ResNet18, EAR). Numbers `_pending_`. |
| C4 | **No ablations.** Does augmentation help? Does pretraining? | Addressed in code — `--no_aug` / `--class_weights` / `--arch` flags + `run_sweep.py`. Numbers `_pending_`. |
| C5 | **Crop-padding mismatch.** `padding=0.1` at `face_detector.py:116` was guessed, never validated against training crop tightness. | Addressed in code — `experiments/crop_sensitivity.py` (synthetic zoom sweep). Curve `_pending_` (needs FER2013 + a checkpoint). |

Plus the correctness floor that had to be rebuilt underneath them:

| # | Defect | Status |
|---|--------|--------|
| C0a | **Test-set leak.** `random_split` over `ImageFolder` puts frames of the *same subject* in train and test. DDD is video frames — near-duplicates. This is why fatigue read 99.97 %. | **Fixed** — `subject_of()` + `GroupShuffleSplit`-style subject-disjoint splitting in `dataset_loader.py`. |
| C0b | **BGR/RGB mismatch at inference.** `get_face_roi` returns BGR; `ToPILImage` reads it as RGB. Training loaded RGB via PIL. Channels swapped at deploy time. | **Fixed** — explicit `cv2.cvtColor` before the transform. |
| C0c | **Uninstallable requirements.** `torch==2.6.0+cu124` with no `--index-url` does not resolve on PyPI. | **Fixed** — plain pins + a commented CUDA install line. |
| C0d | **Dead compute.** Landmarks computed every frame, stored, never read. | **Fixed** — now feeds PERCLOS; gated behind `enable_landmarks`. |
| C0e | Docstring says 468 landmarks; `refine_landmarks=True` returns **478**. | **Fixed** — `face_detector.py`. |

---

## 2. Environment reality

Two environments are in play; the split of labour follows from it.

| | This container | Your laptop |
|---|---|---|
| OS / Python | Linux, 3.11 | Windows, 3.10.11 |
| GPU | none | RTX 3050 6 GB |
| Datasets | none | FER2013, DDD, CK+ |
| Kaggle creds | none | `~/.kaggle/kaggle.json` |
| OpenCV | 5.0.0 | 4.x |

Consequences, and they are not small:

- **Stage 0 and Stage 3 cannot run here.** No data, no credentials, no GPU. They are handed over
  as scripts.
- Everything that can be verified without a dataset **was** verified here, on CPU, with
  synthetic fixtures: EAR maths, PERCLOS windowing, `subject_of` parsing, subject-disjointness of
  the resulting splits, `MultiTaskNet` shapes and gradient routing, round-robin batching,
  class-weight computation, temperature scaling. **61 tests, all passing** — `python
  test_medisight.py`. The full train → evaluate → baseline pipeline was also run end-to-end
  against a synthetic dataset laid out like the real one.
- **`cv2.HOGDescriptor` is not universally available.** Present throughout OpenCV 4.x and in
  `opencv-contrib-python` 5.0; **absent** from `opencv-python` / `-headless` 5.0. `baselines.py`
  ships a NumPy HOG fallback and uses whichever exists, so the baseline is reproducible on any
  install. Both paths are exercised: the NumPy one is unit-tested, and `--force_numpy_hog` pins it
  when you want two machines to agree byte-for-byte.
- **`mediapipe.solutions` was removed in mediapipe 1.0.** `face_detector.py` uses that legacy API,
  so `requirements.txt` now pins `mediapipe>=0.10,<1.0`. This is why EAR/PERCLOS is written as
  pure NumPy over a landmark array rather than calling MediaPipe directly — it stays testable on
  a machine where MediaPipe cannot load at all.

---

## 3. Stage checklist

### Stage 0 — Validate the data pipeline (**BLOCKING**, ~15 min, *runs on your laptop*)

- [ ] `py -3.10 download_datasets.py && py -3.10 preprocess_data.py`
- [ ] `py -3.10 train.py --model pain --dry_run`
- [ ] `py -3.10 train.py --model fatigue --dry_run`
- [ ] `py -3.10 train.py --model emotion --dry_run`
- [ ] Record the split line for pain and fatigue

**What you are looking for.** Each run prints one of two things:

```
Subject-disjoint split: 37 subjects -> 25 train / 6 val / 6 test
```

means `subject_of()` parsed the filenames and grouping worked. Or:

```
!!! WARNING: parsed only 1 distinct subject id from 41793 files
!!! Falling back to RANDOM split -- TEST NUMBERS FROM THIS RUN ARE LEAKED
!!! Sample filenames: A0001.png, A0002.png, ...
```

means the parser does not understand that dataset's naming. **Stop and fix the regex before
anything else** — the sample filenames are printed precisely so you can. Every downstream number
depends on this one line.

`subject_of()` currently handles CK+ (`S010_006_00000017.png` → `S010`) and a set of plausible DDD
conventions. DDD's real layout has never been seen by this code, which is exactly why the warning
is loud and the fallback refuses to be silent.

Also record actual class counts — Stage 2's weighting uses them.

### Stage 1 — No training required

- [x] `perclos.py` — EAR (Soukupová & Čech 2016), PERCLOS tracker, per-person calibration
- [x] Denormalization guard — landmarks × (w, h) before the ratio (see §6, Decision D2)
- [x] Wired into `MediSightAI` as an optional fourth signal + `demo.py` readout & `c` hotkey
- [x] `experiments/crop_sensitivity.py` — synthetic zoom sweep
- [x] Per-epoch history → `results/<model>_history.csv` + curve PNG
- [x] 468 → 478 docstring fix
- [ ] EAR-vs-CNN head-to-head on the DDD test split (needs data)
- [ ] Crop sensitivity curve (needs FER2013 + emotion checkpoint)

### Stage 2 — Changes that affect training

- [x] `class_weights()` from the **train split only**, behind `--class_weights`
- [x] `baselines.py` — majority / HOG+LinearSVC / ResNet18 / EAR
- [x] `MultiTaskNet` — shared MobileNetV2 encoder, 3 heads (7 / 2 / 3)
- [x] Round-robin multi-task loader
- [ ] Run any of it on real data

### Stage 3 — The sweep (*your laptop, overnight*)

- [x] `run_sweep.py` written — one command, produces every table below
- [ ] Ablations A–D (~30 % subsample)
- [ ] Final full runs: emotion, fatigue, pain, multitask

### Stage 4 — Analysis

- [x] `calibrate.py` — temperature scaling, ECE, reliability diagram
- [x] `evaluate.py` — per-class metrics, confusion matrix, most-confidently-wrong grids
- [x] Robustness sweep (brightness / contrast / rotation / blur)
- [ ] Fill every `_pending_` in README / REPORT with measured values

### Stage 5 — Deferred, per instruction

- [ ] Hosted Gradio demo on HuggingFace Spaces

---

## 4. Results tables

All `_pending_`. They fill in from `results/*.json` after Stage 3.

### 4.1 Baselines (same subject-disjoint test split as the trained model)

| Task | Majority class | HOG + LinearSVC | ResNet18 (fine-tuned) | EAR threshold | **Ours** |
|------|----------------|-----------------|-----------------------|---------------|----------|
| Emotion (FER2013, 7-way) | _pending_ | _pending_ | _pending_ | n/a | _pending_ |
| Fatigue (DDD, 2-way) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| Pain (CK+ proxy, 3-way) | _pending_ | _pending_ | _pending_ | n/a | _pending_ |

The ResNet18 column is the honest test of whether `EmotionNet` earns its place. The EAR column is
the honest test of whether `DrowsinessNet` beats sixty-year-old geometry. Both results go in the
report whichever way they fall.

### 4.2 Ablations — emotion, FER2013

Subsample fraction: **_pending_** (target 30 %). Stated next to every number, because a silently
subsampled result reads as a full one.

| Run | Aug | Class weights | Backbone | Val acc | Test acc | Macro-F1 | Disgust recall |
|-----|-----|---------------|----------|---------|----------|----------|----------------|
| A | off | off | EmotionNet | _pending_ | _pending_ | _pending_ | _pending_ |
| B | on  | off | EmotionNet | _pending_ | _pending_ | _pending_ | _pending_ |
| C | on  | on  | EmotionNet | _pending_ | _pending_ | _pending_ | _pending_ |
| D | on  | on  | ResNet18 (pretrained) | _pending_ | _pending_ | _pending_ | _pending_ |

Disgust recall is broken out because it is the ~500-sample class against happy's ~7000 — it is
where weighting either works or does not.

### 4.3 EAR vs. CNN — drowsiness, DDD test split

| Method | Accuracy | Precision (Drowsy) | Recall (Drowsy) | F1 | ms/frame |
|--------|----------|--------------------|-----------------|----|----------|
| EAR threshold (calibrated) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| EAR threshold (fixed 0.21) | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |
| DrowsinessNet | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

**Stated limitation.** PERCLOS is a temporal measure and the DDD test frames are unordered, so
only the *single-frame* EAR threshold is directly comparable here. PERCLOS is evaluated
qualitatively on a recorded webcam clip and reported as such — not folded into this table.

### 4.4 Multi-task vs. separate models

| Task | Separate model | MultiTaskNet | Δ |
|------|----------------|--------------|---|
| Emotion | _pending_ | _pending_ | _pending_ |
| Fatigue | _pending_ | _pending_ | _pending_ |
| Pain | _pending_ | _pending_ | _pending_ |
| **Params (total)** | **5.89 M** | **2.72 M** | **−3.17 M (−54 %)** |
| ms/frame (all three) | _pending_ | _pending_ | _pending_ |

The parameter row is **measured**, not pending — it needs no dataset. Reproduce with
`python models.py`. One shared MobileNetV2 encoder replaces MobileNetV2 + EmotionNet + PainNet,
and one forward pass replaces three. Whether that costs accuracy is the open question.

**Stated risk.** MultiTaskNet standardises everything to 224×224 RGB, so FER2013 gets upsampled
4.7× from 48×48. That may well *cost* emotion accuracy versus the native-resolution model. If it
does, it is a legitimate finding, it stays in this table, and the separate models remain the
shipped default. It does not get buried.

### 4.5 Crop-padding sensitivity

| Effective padding | -20 % (zoom in) | -10 % | 0 % | +10 % (current) | +20 % | +30 % |
|-------------------|------|------|-----|------|------|------|
| Emotion test acc | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ |

Recommended `padding` for `get_face_roi`: **_pending_** (currently `0.1`, unvalidated).

### 4.6 Calibration

| Model | ECE before | ECE after (T-scaled) | Fitted T | Test acc change |
|-------|-----------|----------------------|----------|-----------------|
| Emotion | _pending_ | _pending_ | _pending_ | 0 (T-scaling is argmax-preserving) |
| Fatigue | _pending_ | _pending_ | _pending_ | 0 |
| Pain | _pending_ | _pending_ | _pending_ | 0 |

### 4.7 Robustness (stand-in for demographic fairness — see §5)

| Perturbation | Emotion Δacc | Fatigue Δacc | Pain Δacc |
|--------------|--------------|--------------|-----------|
| Brightness ×0.7 / ×1.3 | _pending_ | _pending_ | _pending_ |
| Contrast ×0.7 / ×1.3 | _pending_ | _pending_ | _pending_ |
| Rotation ±15° | _pending_ | _pending_ | _pending_ |
| Gaussian blur σ=1.5 | _pending_ | _pending_ | _pending_ |

---

## 5. Fairness — what cannot be measured, said plainly

FER2013 and CK+ ship **no demographic metadata**. Per-group accuracy is therefore not measurable
on this data, and no proxy for it is honest — inferring race or gender from face images to then
audit fairness would introduce a second, worse classifier into the evaluation and launder its
errors as findings. **So it is not done.**

What is documented instead:

- **FER2013** — scraped from Google image search, 2013. Known skew toward Western, adult, frontal,
  well-lit faces. Labels are crowd-sourced and noisy; inter-annotator agreement is roughly 65 %,
  which is the real reason ~66 % accuracy is near the practical ceiling and why chasing SOTA here
  proves little.
- **CK+** — 123 subjects, lab-controlled, posed (not spontaneous) expressions, frontal, uniform
  lighting. Posed ≠ genuine affect. A "pain" model built on posed disgust/sadness/surprise is a
  proxy for a proxy, and the report says so.
- **DDD** — driver simulator footage, small subject pool. Subject-disjoint splitting is what makes
  its numbers mean anything at all.

Robustness to controlled perturbation (§4.7) is offered as a *stand-in for deployment-condition
variation only*. It is not a fairness result and is not labelled as one.

---

## 6. Decisions and rationale

**D1 — Restore Round 1 before adding Round 2.** Not optional. Building ablations on a leaked split
produces four precisely-measured meaningless numbers.

**D2 — Denormalize landmarks before computing EAR.** `get_landmarks` returns `x/w, y/h`. EAR is a
ratio of vertical to horizontal distances; on a 1280×720 frame, normalized space is stretched 16:9,
so the ratio is wrong by roughly that factor and *varies with camera resolution*. `perclos.py`
multiplies by `(w, h)` first. `test_medisight.py` asserts the same face at 640×480 and 1280×720
yields the same EAR — that test fails loudly if anyone removes the guard.

**D3 — Per-person EAR calibration, not a fixed 0.21.** Baseline EAR varies with eye shape, glasses
and camera angle. A fixed threshold is wrong for somebody, guaranteed. Auto-calibrate from the
first ~60 open-eye frames, threshold = `ratio × baseline` (default 0.75), manual override
available, `c` re-calibrates in the demo. The fixed-threshold variant is still evaluated in §4.3
so the choice is defended with a number rather than an assertion.

**D4 — Validate now, retrain once, later.** Four planned changes alter what or how we train (class
weighting, shared backbone, crop fix, baselines). A full retrain before those land would be thrown
away. Hence `--dry_run` first, then one organised sweep.

**D5 — Ablate on a subsample, ship on full data.** Ablations answer *relative* questions and
tolerate a 30 % subsample; final models do not. The fraction is logged beside every ablation number.

**D6 — NumPy HOG fallback.** `cv2.HOGDescriptor` vanished in OpenCV 5.0. The baseline uses cv2's
when available and a NumPy implementation otherwise, so the number is reproducible on both.

**D7 — Negative results stay in.** MultiTaskNet losing to separate models, ResNet18 beating
EmotionNet, EAR beating DrowsinessNet — each of these is a publishable outcome for this project.
The tables above have no cells that can only be filled by good news.

---

## 7. Time and compute

| Stage | Where | Estimate |
|-------|-------|----------|
| 0 — pipeline validation | laptop | ~15 min (+ download time, first run) |
| 1 — PERCLOS, crop, logging | done here | — |
| 2 — weights, baselines, MultiTaskNet | done here | — |
| 3a — ablations A–D (30 % subsample) | laptop, GPU | 1–2 h |
| 3b — final full runs (×4) | laptop, GPU | 3–5 h (DDD at 224² dominates) |
| 3 — realistic total | laptop, GPU | one overnight job |
| 4 — analysis + docs | mixed | ~1 h once 3 lands |

---

## 8. Explicitly not doing

Docker / CI / microservices (resume padding). Chasing FER2013 SOTA (~66 % is already near
inter-annotator agreement; +4 % costs a lot and proves little). A fourth task. Inferring
demographics to fake a fairness audit.
