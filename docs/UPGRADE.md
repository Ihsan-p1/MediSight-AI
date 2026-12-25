# MediSight-AI — Upgrade Tracker

Audit trail for the depth pass. Every claim here is either **measured** (a number, with the
command that produced it) or **pending** (no number, and no pretending otherwise).

**Rule for this document: a table cell is never filled with a guess.** `_pending_` means the run
has not happened. If you see a number, it came out of a script in this repo.

---

> **Newer drowsiness result (REPORT §4.2a):** with all 28 people tested once, `DrowsinessNet` scores
> 0.5655 and the eye measure 0.7556. The drowsiness figures below come from four test people. This file is
> the log of the earlier pass and is otherwise unchanged.

## 0. Starting position (corrected)

The plan for this round assumed a completed "Round 1" correctness pass. **It was not present on
this branch.** `claude/medisight-depth-validation-kzn5b5` was byte-identical to `main` at commit
`a71b467`. Verified absent: `subject_of()`, subject-disjoint splitting, `medisight/evaluate.py`,
`tests/test_medisight.py`, per-class metrics. Verified still broken: `random_split` on DDD/CK+
(`medisight/dataset_loader.py:77,102`), BGR frames fed to `ToPILImage` (`medisight/medisight_ai.py:187,210,233`),
uninstallable `requirements.txt`, README quoting the leaked 65.91 / 99.97 / 100 %.

So this round does both jobs: it restores the correctness floor *and* adds the depth work. The
five critiques below are unchanged; the status column reflects reality, not the plan's assumption.

---

## 1. The critiques

| # | Critique | Status |
|---|----------|--------|
| C1 | **"Multi-modal" is a lie.** Three independent classifiers sharing a face detector. No shared representation, no fusion. | **Closed, negatively.** `MultiTaskNet` (shared MobileNetV2 encoder, 3 heads) + round-robin loader, 54 % fewer parameters. Measured: emotion −0.0592, fatigue −0.3083, pain +0.0769 (§4.4). Separate models stay the default; the shared encoder is reported as a trade-off, not a win. |
| C2 | **Fatigue is temporal, modelled per-frame.** The 478-point mesh — the standard drowsiness signal — is computed and thrown away. | **Closed.** `medisight/perclos.py` (EAR + PERCLOS + per-person calibration), wired into `MediSightAI` and `scripts/demo.py`. The per-person design is vindicated and its constant was not: measured per driver against the open-eye percentile the tracker estimates, the closure ratio is 0.902 ± 0.050, not the 0.75 that shipped, and at 0.75 the calibration scored *no better than none* (0.6013 against 0.6094). With the ratio fitted on the validation drivers (0.9148), per-person EAR reaches 0.7604 on the held-out four and **beats `DrowsinessNet`'s 0.6895 ± 0.0845** (§4.3). What is still unmeasured is the temporal half: 60 *consecutive* calibration frames, and PERCLOS itself. |
| C3 | **No baselines.** 66 % compared to what? | **Closed, and it cost us two.** `medisight/baselines.py` (majority, HOG+LinearSVC, ResNet18, EAR), §4.1. Emotion beats ResNet18 by 6.7 sd. **Fatigue leads every *global* EAR threshold by at most 1.07 sd and loses to per-person calibrated EAR by 0.84 sd. Pain loses to HOG+SVM by 15 macro-F1 points.** Only emotion's architecture is vindicated. |
| C4 | **No ablations.** Does augmentation help? Does pretraining? | **Closed.** §4.2. Augmentation helps (+0.0205). Pretraining does not (−0.0045). Class weighting loses on every axis including minority F1, and was removed from the shipped emotion model. |
| C5 | **Crop-padding mismatch.** `DEFAULT_FACE_PADDING = 0.1` in `medisight/face_detector.py` was guessed, never validated against training crop tightness. | **Closed, partially — and the original plan for it was wrong.** §4.5. The sweep cannot name a padding (its peak is an artifact of the method), only the asymmetry: too tight costs 1.309/unit against 0.641/unit too loose. `0.1` retained as a documented choice. |
| C6 | **Every number came from one seed.** Not in the original critique list; added after the fatigue training curve was read. | **Closed.** §4.8. Four seeds per task. Fatigue's spread is 0.0807 — an order of magnitude above emotion's 0.0027 — and its validation accuracy does not predict its test accuracy at all. |

Plus the correctness floor that had to be rebuilt underneath them:

| # | Defect | Status |
|---|--------|--------|
| C0a | **Test-set leak.** `random_split` over `ImageFolder` puts frames of the *same subject* in train and test. DDD is video frames — near-duplicates. This is why fatigue read 99.97 %. | **Fixed** — `subject_of()` + `GroupShuffleSplit`-style subject-disjoint splitting in `medisight/dataset_loader.py`. |
| C0b | **BGR/RGB mismatch at inference.** `get_face_roi` returns BGR; `ToPILImage` reads it as RGB. Training loaded RGB via PIL. Channels swapped at deploy time. | **Fixed** — explicit `cv2.cvtColor` before the transform. |
| C0c | **Uninstallable requirements.** `torch==2.6.0+cu124` with no `--index-url` does not resolve on PyPI. | **Fixed** — plain pins + a commented CUDA install line. |
| C0d | **Dead compute.** Landmarks computed every frame, stored, never read. | **Fixed** — now feeds PERCLOS; gated behind `enable_landmarks`. |
| C0e | Docstring says 468 landmarks; `refine_landmarks=True` returns **478**. | **Fixed** — `medisight/face_detector.py`. |
| C0f | **`torch.load` unpickles by default**, so any `.pth` dropped into `checkpoints/` executes its own code. README points users at a Google Drive folder for the old checkpoints, which makes that path reachable with a file the user did not build. The `weights_only=True` default only arrived in torch 2.6; `requirements.txt` allows 2.2. | **Fixed** — `weights_only=True` passed explicitly at all four load sites (`scripts/train.py` ×2, `medisight/evaluate.py`, `medisight/medisight_ai.py`). Everything saved here is a plain `state_dict`, so the restricted loader costs nothing. |
| C0g | Model-loading messages used `✓` / `⚠`, which raised `UnicodeEncodeError` on a cp1252 Windows console the moment output was piped to a file. | **Fixed** — ASCII markers in `medisight/medisight_ai.py`. |
| C0h | **Capped baselines sampled a contiguous head.** `ImageFolder` sorts by class and the subject-disjoint split hands out whole subjects, so `range(3000)` of DDD's test split is one driver of four at a shifted class balance, and `range(8000)` of its train split is three drivers of twenty. Every fatigue EAR and HOG number was measured on a different set from the model it was compared against. `evaluate.robustness_sweep` had already fixed this for its own subset, with a comment and a test; the fix was never carried across. | **Fixed** — `baselines.subsample_indices` (seeded `randperm`), used by `collect_ears` and `hog_features`, with a test. Re-measured: fatigue HOG 0.6189 → 0.4357, fatigue EAR 0.6380 → 0.6151, and §4.3's conclusion reversed. |
| C0i | **`medisight/evaluate.py --tag` renamed the output without selecting the checkpoint**, so `--tag emotion_cw` scored `emotion_best.pth` and wrote `emotion_cw_eval.json` — a file that reads as a measurement of a run that was never evaluated. | **Fixed** — the tag now derives the checkpoint path unless `--checkpoint` or `--multitask` says otherwise, and a missing checkpoint is an error rather than a silent fallback. Every existing result JSON was re-checked; only this one was affected. |
| C0j | **`_brightness` was additive in normalised space**, so "×0.7" meant −0.30 of the pixel range for emotion and pain (std 0.5) but −0.135 for fatigue (ImageNet std ≈0.225). The robustness table compared perturbations 2.2× apart in strength under one label. | **Fixed** — multiplicative in pixel space, with the task's normalisation passed in, and a test asserting equal strength across tasks. Re-measured in §4.7. |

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
  class-weight computation, temperature scaling. **78 tests, all passing** — `python -m unittest discover tests`. The full train → evaluate → baseline pipeline was also run end-to-end
  against a synthetic dataset laid out like the real one.
- **`cv2.HOGDescriptor` is not universally available.** Present throughout OpenCV 4.x and in
  `opencv-contrib-python` 5.0; **absent** from `opencv-python` / `-headless` 5.0. `medisight/baselines.py`
  ships a NumPy HOG fallback and uses whichever exists, so the baseline is reproducible on any
  install. Both paths are exercised: the NumPy one is unit-tested, and `--force_numpy_hog` pins it
  when you want two machines to agree byte-for-byte.
- **`mediapipe.solutions` was removed between 0.10.21 and 0.10.35**, not in 1.0 as an earlier note
  in this file claimed. `medisight/face_detector.py` uses that legacy API, so `requirements.txt` pins
  `mediapipe>=0.10,<0.10.30`. This is why EAR/PERCLOS is written as pure NumPy over a landmark
  array rather than calling MediaPipe directly — it stays testable on a machine where MediaPipe
  cannot load at all.
- **mediapipe, protobuf and tensorflow cannot share one interpreter here.** mediapipe 0.10.x needs
  `protobuf < 5` (it calls `MessageFactory.GetPrototype`); tensorflow ≥ 2.20 ships protobuf 6.31
  gencode that refuses to load under a 4.x runtime. mediapipe imports tensorflow inside a
  `try/except ImportError`, so a *missing* tensorflow is harmless and a *broken* one is fatal — the
  exception escapes the except clause. Hence the mandatory virtualenv, which simply has no
  tensorflow in it. Anything that drags protobuf forward (`pip install kaggle`) reintroduces the
  break.

---

## 3. Stage checklist

### Stage 0 — Validate the data pipeline (**BLOCKING**, ~15 min, *runs on your laptop*)

- [x] `py -3.10 -m scripts.download_datasets && py -3.10 -m scripts.preprocess_data`
- [x] `py -3.10 -m scripts.train --model pain --dry_run`
- [x] `py -3.10 -m scripts.train --model fatigue --dry_run`
- [x] `py -3.10 -m scripts.train --model emotion --dry_run`
- [x] Split lines recorded: DDD 28 subjects -> 20/4/4 (28913/6351/6529), all 41793 files
      parsed; CK+ 98 subjects -> 68/15/15 (354/78/78)

**What you are looking for.** Each run prints one of two things:

```
Subject-disjoint split: 28 subjects -> 20 train / 4 val / 4 test (28913/6351/6529 images)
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

- [x] `medisight/perclos.py` — EAR (Soukupová & Čech 2016), PERCLOS tracker, per-person calibration
- [x] Denormalization guard — landmarks × (w, h) before the ratio (see §6, Decision D2)
- [x] Wired into `MediSightAI` as an optional fourth signal + `scripts/demo.py` readout & `c` hotkey
- [x] `experiments/crop_sensitivity.py` — synthetic zoom sweep
- [x] Per-epoch history → `results/<model>_history.csv` + curve PNG
- [x] 468 → 478 docstring fix
- [x] EAR-vs-CNN head-to-head on the DDD test split (§4.3)
- [x] Crop sensitivity curve (§4.5) -- run, and it establishes the slope, not the value

### Stage 2 — Changes that affect training

- [x] `class_weights()` from the **train split only**, behind `--class_weights`
- [x] `medisight/baselines.py` — majority / HOG+LinearSVC / ResNet18 / EAR
- [x] `MultiTaskNet` — shared MobileNetV2 encoder, 3 heads (7 / 2 / 3)
- [x] Round-robin multi-task loader
- [x] Run all of it on real data

### Stage 3 — The sweep

- [x] `scripts/run_sweep.py` written — one command, produces every table below
- [x] Ablations A–D (30 % subsample, 8 epochs)
- [x] Final full runs: emotion, fatigue, pain, multitask (15 epochs, full data)
- [x] Whole sweep: 28 recorded steps, 7941 s (132.4 min) of measured step time, spanning
      08:45-11:55 wall clock; `final_multitask` alone is 3602 s. All splits clean. The earlier
      "24 steps, 37.4 min" in this file counted an intermediate state of the run.

### Stage 4 — Analysis

- [x] `scripts/calibrate.py` — temperature scaling, ECE, reliability diagram
- [x] `medisight/evaluate.py` — per-class metrics, confusion matrix, most-confidently-wrong grids
- [x] Robustness sweep (brightness / contrast / rotation / blur)
- [x] `experiments/seed_variance.py` — 4 seeds per task, flags leads inside the spread
- [x] Fill every measured value into README / REPORT
- [x] `experiments/ear_threshold.py` — fit the EAR threshold on val, score once on test
- [x] `experiments/benchmark_fps.py` — throughput, per stage (§4.9)

### Stage 5 — Deferred, per instruction

- [ ] Hosted Gradio demo on HuggingFace Spaces

### Outstanding

- [ ] **Fatigue does not generalise across people** (REPORT §4.2a). Deduplicate near-identical DDD
      frames, add an LR schedule and early stopping so checkpoint selection has a real curve.
      Across all 28 drivers the CNN scores 0.5655 (against 0.5347 always "drowsy"), so the bar
      to beat is per-person EAR at 0.7556 (or 0.6827 for the fixed 0.21 threshold).
- [ ] **The pain CNN is not justified by its own numbers** (§4.1). Either ship HOG + LinearSVC for
      that task or obtain UNBC-McMaster. A CNN on 354 images is not defensible on this evidence.
- [ ] **Ship per-person EAR as the fatigue path** (§4.3, REPORT §4.2a). Over all 28 drivers it
      scores 0.7556 (and fixed 0.21 scores 0.6827) against `DrowsinessNet`'s 0.5655, beating the
      CNN on 20 of 28 people with one constant instead of 2.2 M parameters. `MediSightAI` still
      routes fatigue through the CNN.
- [ ] **Measure the *temporal* half of the per-person path** (§4.3). The constant is settled
      (0.9148, fitted on the validation drivers, against their open-eye percentiles). What remains is
      that a real calibration window is 60 *consecutive* correlated frames rather than the 60 random
      open-eye ones resampled in §4.3, and that
      PERCLOS needs ordered frames with timestamps. Both need a recorded clip per individual with
      ground-truth eye state — a data-collection task.
- [ ] **Shrink or drop `DrowsinessNet`** (§4.9). MobileNetV2 at 224×224 for two classes costs more
      time than everything else in the pipeline combined, and loses to the EAR threshold that costs
      nothing beyond landmarks (REPORT §4.2a).
- [ ] **Train multiple seeds per fold on the 28-driver split.** Each of the seven rounds in REPORT
      §4.2a was trained once, leaving per-fold seed variance unmeasured.
- [ ] **Audit the remaining capped paths.** C0h was found in two places. `--robustness_limit`,
      `--hog_limit`, `--ear_limit` and `--subsample` are now all seeded-random, but any future cap
      is the same trap.

---

## 4. Results tables

Measured. Regenerate with `python -m scripts.run_sweep` (writes `docs/ABLATIONS.md`) followed by
`python -m experiments.seed_variance`. Interpretation lives in `REPORT.md` §4; this section is the
numbers.

Splits used, stated once:

- **emotion** — official FER2013 train/test partition, train folder divided 22967/5742 into
  train/val. FER2013 ships no subject ids, so subject overlap is *unverifiable* in either
  direction. This is not called subject-disjoint anywhere.
- **fatigue** — subject-disjoint, 28 subjects → 20 train / 4 val / 4 test (28913/6351/6529 images)
- **pain** — subject-disjoint, 98 subjects → 68 train / 15 val / 15 test (354/78/78 images)

### 4.1 Baselines (same test split as the trained model)

Test accuracy:

| Task | Majority class | HOG + LinearSVC | ResNet18 (fine-tuned) | EAR @0.21 | **Ours** |
|------|----------------|-----------------|-----------------------|-----------|----------|
| Emotion (FER2013, 7-way) | 0.2471 | 0.3709 | 0.5841 | n/a | **0.6344** |
| Fatigue (DDD, 2-way) | 0.5450 | 0.4357 | 0.5290 | 0.6151 | **0.8165** |
| Pain (CK+ proxy, 3-way) | 0.5385 | **0.9872** | 0.8974 | n/a | 0.9103 |

**These numbers changed after an audit.** The capped baselines — HOG at 8000 training images, EAR at
3000 test images — took contiguous head slices of splits that are sorted by class *and* by subject.
Fatigue's HOG therefore trained on 3 of 20 drivers (X, ZC, Y) and its EAR scored on 1 of 4 (A, plus
337 frames of O). Both now draw seeded random subsets via `baselines.subsample_indices`, and both
fatigue cells moved: HOG 0.6189 → 0.4357, EAR 0.6380 → 0.6151. Emotion's HOG moved 0.3566 → 0.3709
(FER2013 indices are pre-shuffled, so its head slice was already near-random). Pain has 354 training
images, below the cap, so it never sampled at all.

**HOG on fatigue now sits below the majority-class rate on accuracy.** Trained on three drivers it
scored 0.6189; trained on all twenty it scores 0.4357 against a 0.5450 floor. A linear SVM over HOG
features cannot fit twenty drivers' appearance, and the earlier figure was that inability being
hidden by a homogeneous training set.

The "Ours" column is the shipped seed-42 checkpoint. Judged on macro-F1 against the four-seed
spread from §4.8, which is the comparison that actually settles anything:

| Task | Ours (macro-F1) | Best baseline | Lead | Verdict |
|------|-----------------|---------------|------|---------|
| Emotion | 0.5953 ± 0.0093 | ResNet18 0.5329 | +0.0624 | clears spread by 6.7 sd |
| Fatigue | 0.6895 ± 0.0845 | EAR, per-person 0.7604 | **−0.0709** | **loses by 0.84 sd**; it leads the *global* EAR rows by 1.07 sd (0.21) and 0.95 sd (formula), so the verdict turns on whether the baseline is allowed to calibrate |
| Pain | 0.8255 ± 0.0329 | HOG+SVM 0.9784 | **−0.1530** | **loses**; also −0.0025 vs ResNet18, inside the spread |

Seed spread is not the only uncertainty. §4.8 adds the 95 % Wilson interval on test accuracy, which
is the wider of the two for emotion (7178 images) and much wider for pain (78 images, ±0.0683).

The ResNet18 column was the honest test of whether `EmotionNet` earns its place: it does, on
emotion. The same column says the pain CNN does **not** — a HOG + LinearSVC pipeline beats it by 15
macro-F1 points on 354 training images.

The EAR column was the honest test of whether `DrowsinessNet` beats classical geometry. Against a
single global threshold it does, barely: 1.07 sd over the literature 0.21, 0.95 sd over the
transferred formula. Against geometry allowed to calibrate per person it does not — 0.6895 ± 0.0845
against 0.7604, or 0.84 sd the wrong way. Both results go in the report as they fell. Only emotion's
architecture is vindicated by its own baselines.

### 4.2 Ablations — emotion, FER2013

Subsample fraction: **30 %** of the train split, 8 epochs (val and test at full size). Stated next
to every number, because a silently subsampled result reads as a full one. These answer *relative*
questions only; the absolute accuracies are not comparable to §4.1.

| Run | Aug | Class weights | Backbone | Val acc | Test acc | Macro-F1 | Disgust recall |
|-----|-----|---------------|----------|---------|----------|----------|----------------|
| A | off | off | EmotionNet | 0.5371 | 0.5343 | 0.4784 | 0.1892 |
| B | on  | off | EmotionNet | 0.5472 | 0.5548 | 0.4963 | 0.2072 |
| C | on  | on  | EmotionNet | 0.4641 | 0.4649 | 0.3801 | 0.3964 |
| D | on  | on  | ResNet18 (pretrained) | 0.4525 | 0.4604 | 0.3878 | 0.3964 |

Disgust recall is broken out because it is the 346-sample class against happy's 5799 — it is where
weighting either works or does not.

**It does not.** A→B: augmentation helps (+0.0205 acc), kept. B→C: class weighting costs 9 accuracy
points and 12 macro-F1 points to buy disgust recall. Re-run at full budget (15 epochs, full data,
the shipped configuration) to check that the ablation budget was not the cause:

| emotion, 15 epochs, full data | Acc | Macro-F1 | Disgust prec | Disgust recall | Disgust F1 |
|---|---|---|---|---|---|
| with `--class_weights` | 0.6098 | 0.5675 | 0.309 | 0.802 | 0.446 |
| without | **0.6344** | **0.6014** | 0.634 | 0.468 | **0.539** |

Recall rises 0.47 → 0.80 but precision collapses 0.63 → 0.31, so even disgust's own F1 falls.
Weighting loses on every axis including the one it exists to win. **Removed from the shipped
emotion model**; `scripts/run_sweep.py` now sets it per task via `CLASS_WEIGHTED`:

| Task | Imbalance | Weighted? | Reason |
|------|-----------|-----------|--------|
| emotion | 5799 : 346 (16.8:1) | no | measured above |
| fatigue | 3558 : 2971 (1.20:1) | no | weights would be near-identity |
| pain | 42 : 27 : 9 (4.7:1) | yes | kept, but 78 test images is too few to measure the trade-off |

C→D: ResNet18 does not rescue it (−0.0045). ImageNet features transfer poorly to 48×48 grayscale
faces upsampled to 224×224.

### 4.3 EAR vs. CNN — drowsiness, DDD test split

**Every number in this section was re-measured after an audit.** The first version scored EAR on
`range(3000)` of a split sorted by class and subject — driver A plus 337 frames of driver O, one
person out of four, at a 58.3/41.7 class balance instead of 54.5/45.5. Two conclusions drawn from
it were wrong, in opposite directions. What follows uses the full 6529-frame test split and the full
6351-frame validation split, MediaPipe finding a face in every frame of both.

| Method | Accuracy | Macro-F1 | Precision (Drowsy) | Recall (Drowsy) | Detection |
|--------|----------|----------|--------------------|-----------------|-----------|
| EAR, self-calibrated on test (0.2015) | 0.5941 | 0.5679 | — | — | 6529/6529 |
| EAR, fitted on validation (0.2083) | 0.6128 | 0.5954 | 0.818 | 0.372 | 6529/6529 |
| EAR, literature 0.21 | 0.6151 | 0.5993 | 0.813 | 0.382 | 6529/6529 |
| **EAR, `0.75 × p75` of validation (0.2145)** | **0.6202** | **0.6094** | — | — | 6529/6529 |
| *(diagnostic)* EAR at test's own optimum (0.2284) | 0.6298 | 0.6294 | — | — | 6529/6529 |
| EAR, per-person `0.75 × own open-eye p75` *(former default)* | 0.6231 | 0.6013 | — | — | 6529/6529 |
| EAR, per-person `0.9455 × own open-eye p75` *(wrong denominator)* | 0.7416 | 0.7310 | — | — | 6529/6529 |
| **EAR, per-person `0.9148 × own open-eye p75`** | **0.7628** | **0.7604** | — | — | 6529/6529 |
| *(oracle)* EAR at each driver's own optimum | 0.7813 | 0.7801 | — | — | 6529/6529 |
| DrowsinessNet (seed 42) | 0.8165 | 0.8078 | 0.771 | 0.945 | n/a |
| DrowsinessNet (4-seed mean) | 0.6995 ± 0.0807 | 0.6895 ± 0.0845 | — | 0.778 ± 0.137 | n/a |

```bash
python -m experiments.ear_threshold --limit 999999   # global: sweeps val, scores test once
python -m experiments.perclos_ratio                  # per-person: fits the ratio on val drivers
python -m medisight.baselines --model fatigue --baseline ear --ear_limit 999999   # 0.21, the default
python -m medisight.baselines --model fatigue --baseline ear --ear_calibrate      # self-calibrating variant
```

Sweeping on validation and scoring once on test is what makes the number honest; a sweep on test
would report the best of 200 tries as if it were one.

Rows 1–5 of the table are all *global*: one threshold for four different people. Read on that
footing:

1. **The formula edges ahead, but on mechanism rather than merit.** `0.75 × p75` from validation
   gives 0.6094, above the literature's 0.5993 and above a threshold fitted directly on validation
   (0.5954). Every candidate sits on the rising side of the pooled curve (test optimum 0.2284, above
   them all), so the largest candidate wins by arithmetic and the ranking is the ranking by
   magnitude. The one-driver run had the pooled optimum at 0.2134 with the formula at 0.1778, and
   the formula lost. Per test driver the margin over 0.21 is +0.0097 (sd 0.0040, all four positive):
   real, small, and unable to clear p = 0.05 with n = 4. It also flips sign on the validation
   drivers, two of whose own optima sit below both candidates.
2. **The implied pooled ratio is not `closure_ratio` and is not stable.** 0.2083 / 0.2860 = 0.7285
   on validation, but 0.2284 / 0.2687 = **0.8502** on test. Quoting the first alone as "within 3 % of
   0.75" picks the convenient side of a 17 % spread.
3. **Self-calibration is the worst option** (0.5679) — taking the percentile from the split being
   scored. That was `baseline_ear`'s old default and the source of the original "calibrated loses to
   fixed" claim. That claim was true of *that variant* and wrong about the formula.
4. **The 0.6294 diagnostic is the ceiling for one shared threshold**, not for single-frame EAR. See
   below.

**The per-person measurement — `experiments/perclos_ratio.py`.** `PerclosTracker` multiplies *one
person's* 75th percentile, which is a different quantity from the pooled percentile above — and the
difference sits in the numerator. The four validation drivers' own percentiles average 0.2739
against the pool's 0.2860 (within 4 %), but their own best thresholds average 0.2592 against the
0.2083 fitted on the pool: one shared threshold trades a wide-eyed driver's recall against a
narrow-eyed driver's precision and lands 20 % below what any of them would pick. Measured directly
— each driver's own optimum over its own p75 — the ratio is **0.902 ± 0.050** across all eight
val+test drivers, range 0.794–0.950.

The percentile is taken over each driver's **open-eye** frames, because that is what the tracker
estimates: `scripts/demo.py` says *"keep eyes open, then press C"*, and `_maybe_calibrate` takes the 75th
percentile of whatever those 60 frames held. It runs 1.8 % (ZB) to 6.4 % (K) above the all-frame
percentile. Both columns are below, because the pooled quotient above has an all-frame denominator
and comparing it to anything else would repeat the mix-up this section is about.

| Driver | Split | p75 open-eye | p75 all | Own optimum | Own macro-F1 | Own ratio | ÷ p75 all |
|---|---|---|---|---|---|---|---|
| C | val | 0.3905 | 0.3863 | 0.3710 | 0.5263 | 0.9502 | 0.9605 |
| P | val | 0.2107 | 0.1923 | 0.1860 | 0.8087 | 0.8826 | 0.9673 |
| ZA | val | 0.2292 | 0.2263 | 0.2070 | 0.8009 | 0.9033 | 0.9149 |
| ZB | val | 0.2957 | 0.2906 | 0.2730 | 0.6396 | 0.9233 | 0.9393 |
| A | test | 0.2385 | 0.2333 | 0.2130 | 0.6963 | 0.8931 | 0.9132 |
| K | test | 0.3400 | 0.3195 | 0.2700 | 0.8670 | 0.7941 | 0.8451 |
| O | test | 0.3145 | 0.3032 | 0.2890 | 0.8860 | 0.9189 | 0.9533 |
| U | test | 0.2641 | 0.2580 | 0.2510 | 0.7016 | 0.9504 | 0.9728 |

Two readings, pointing opposite ways:

* **The threshold does not transfer between people.** Best thresholds span 0.186–0.371, a factor of
  two. No global constant serves all eight, which is why the global table tops out where it does.
* **The ratio does transfer.** Taking the mean over the four *validation* drivers gives 0.9148 with
  no test driver informing it. Applied to the test drivers it scores **0.7604** macro-F1, against
  0.6094 for the best global threshold — and it is the 0.75 that was wrong, not the design: the
  shipped `0.75 × own p75` scores **0.6013**, *no better than not calibrating at all*.
  `perclos.DEFAULT_CLOSURE_RATIO` is now 0.9148.

Two caveats on that constant, neither of which changes the verdict:

* **The denominator is part of the constant.** Fitting the same ratio against all-frame percentiles
  gives 0.9455; multiplied by the open-eye baseline the tracker measures, it sets thresholds ~3 %
  high, over-flags Drowsy and scores 0.7310 — giving back 0.0294 of a 0.1510 gain. That version
  shipped for one revision.
* **Driver C is weakly identified.** Its curve peaks at macro-F1 0.5263 and is bimodal: the macro-F1
  argmax is 0.3710 (ratio 0.9502), the accuracy argmax 0.3100 (ratio 0.802). So C's contribution
  depends on the objective, and the sd 0.0288 over four validation drivers understates the real
  uncertainty. The measured range 0.79–0.95 is nowhere near 0.75 either way.

**Consequence for §4.1 — the fatigue CNN loses.** EAR is the strongest fatigue baseline by a
distance: 0.7604 per-person, against HOG+SVM's 0.3929. `DrowsinessNet`'s 4-seed macro-F1 of
0.6895 ± 0.0845 leads every *global* EAR row (+0.0902 over 0.21 = 1.07 sd; +0.0801 over the formula
= 0.95 sd) and **trails the per-person row by 0.0709, i.e. 0.84 sd the wrong way**. The two carry
different uncertainties and neither rescues the CNN: the CNN's ±0.0845 is seed spread, while
per-person EAR has no seed and instead has a Wilson 95 % accuracy interval of 0.7523–0.7729 against
the CNN's 0.6882–0.7105 — disjoint — plus ±0.0039 from where the 60-frame calibration window falls
(worst of 400 draws 0.7488, still ahead). A MobileNetV2 trained on 28 913 images from 20 drivers is
beaten by one line of geometry and a single constant fitted on four.

The sd figure is the fragile part of that sentence: against the all-frame-fitted ratio the same
baseline scores 0.7310, a lead of only 0.49 sd. The Wilson intervals stay disjoint in both cases, so
quote the interval, not the sd, and fit the ratio against the denominator the tracker produces.

**The 0.6294 "ceiling" was a ceiling on the wrong thing.** It is the best any single *shared*
threshold reaches even reading the test labels, and it was used as the argument that single-frame
EAR is exhausted. Per-driver optima reach 0.8860 (O) and 0.8670 (K), and a non-oracle per-person
rule reaches 0.7604. PERCLOS keeps its case — a temporal window supplies what one frame cannot —
but not from this number.

**What is still not measured.** The tracker estimates its percentile from 60 *consecutive*
correlated frames, not the 60 random open-eye ones resampled above (0.7605 ± 0.0039, worst of 400
draws 0.7488), and PERCLOS needs ordered frames with timestamps. Both need a recorded clip per individual with ground-truth eye state; no split here
provides one.

**Stated limitation.** PERCLOS is a temporal measure and the DDD test frames are unordered, so only
the *single-frame* EAR threshold is directly comparable here. PERCLOS is not folded into this
table.

### 4.4 Multi-task vs. separate models

Test accuracy:

| Task | Separate model | MultiTaskNet | Δ |
|------|----------------|--------------|---|
| Emotion | 0.6344 | 0.5752 | −0.0592 |
| Fatigue | 0.8165 | 0.5082 | **−0.3083** |
| Pain | 0.9103 | 0.9872 | **+0.0769** |
| **Params (total)** | **5.89 M** | **2.72 M** | **−3.17 M (−54 %)** |
| ms/frame, three models only (1280×720, §4.9) | 35.5 | not measured | — |

The parameter row needs no dataset. Reproduce with `python medisight/models.py`. One shared MobileNetV2
encoder replaces MobileNetV2 + EmotionNet + PainNet, and one forward pass replaces three.

**The stated risk came true and is not buried.** MultiTaskNet standardises everything to 224×224
RGB, so FER2013 is upsampled 4.7× from 48×48. Emotion loses 6 points. Fatigue falls to 0.5082 —
barely above its 0.5450 majority-class rate, i.e. the shared encoder learns essentially nothing
usable for drowsiness. Only pain gains, which is the expected direction: with 354 training images
it is the one task that cannot afford its own representation. **The separate models remain the
shipped default.**

### 4.5 Crop-padding sensitivity

| Effective padding | −20 % (zoom in) | −10 % | 0 % | +10 % (current) | +20 % | +30 % |
|-------------------|------|------|-----|------|------|------|
| Emotion test acc | 0.3727 | 0.5620 | 0.6344 | 0.5913 | 0.5095 | 0.4422 |

Recommended `padding` for `get_face_roi`: **still `0.1`, now as a documented choice.**

This experiment **cannot** name the correct padding, and the earlier plan to read it off the peak
was wrong. The peak at 0 % is an artifact: 0 means "test image untouched", and untouched FER2013
crops already carry exactly the tightness the model trained on, so the peak lands there by
construction. The MediaPipe bounding box is a different reference frame from the FER2013 crop and
nothing here maps between the two.

What it does measure is asymmetry: **1.309 accuracy lost per unit too tight against 0.641 per unit
too loose.** Being tight costs about twice as much, so the actionable conclusion is directional —
when uncertain, err loose.

### 4.6 Calibration

| Model | ECE before | ECE after (T-scaled) | Fitted T | Test acc change |
|-------|-----------|----------------------|----------|-----------------|
| Emotion | 0.0365 | 0.0244 | 1.098 | 0 (T-scaling is argmax-preserving) |
| Fatigue | 0.1512 | 0.1243 | 2.082 | 0 |
| Pain | 0.0704 | 0.0616 | 0.441 | 0 |

Fatigue needs T = 2.08 — its logits must be halved before its confidences mean anything, which is
the numerical form of the instability in §4.8.

Pain needs T = 0.441, **below 1**: that model is *under*-confident and calibration sharpens it,
which is the opposite of the standard finding (Guo et al., 2017). The likely cause is a saturated
validation set — pain's `best_val` reaches 1.0000 on three of four seeds, so the temperature is
fitted against data the model gets perfect. Treat the pain calibration figure as unreliable.

### 4.7 Robustness (stand-in for demographic fairness — see §5)

Accuracy deltas against clean, on a seeded random 2000-image subset:

| Perturbation | Emotion Δacc | Fatigue Δacc | Pain Δacc |
|--------------|--------------|--------------|-----------|
| Brightness ×0.7 | −0.0140 | **−0.2070** | −0.0513 |
| Brightness ×1.3 | −0.0035 | −0.0685 | −0.0256 |
| Contrast ×0.7 | −0.0145 | +0.0400 | +0.0128 |
| Contrast ×1.3 | +0.0015 | −0.0585 | +0.0256 |
| Rotation −15° | −0.0510 | −0.1495 | −0.0513 |
| Rotation +15° | −0.0580 | −0.0200 | −0.1667 |
| Gaussian blur σ=1.5 | **−0.2395** | −0.0655 | −0.0769 |

**Brightness was not comparable across tasks until this run.** `_brightness` added `(f − 1) × 2.0`
in *normalised* space; emotion and pain normalise with std 0.5 and fatigue with ImageNet's ≈0.225,
so "×0.7" meant −0.30 of the pixel range for two tasks and −0.135 for the third. It is now a true
multiply in pixel space. Under identical 30 % dimming: emotion −0.0140, pain −0.0513, fatigue
−0.2070.

Emotion's failure mode is blur, unsurprising at 48×48. Fatigue's is dimming — a deployment problem
rather than an academic one, since a drowsy driver at night is exactly the low-light case, and the
correction widened the gap rather than closing it.

### 4.8 Seed variance

Not in the original plan. Added after reading the fatigue training history rather than glancing at
it: 0.9888 training accuracy in **epoch 1**, then validation accuracy oscillating 0.338–0.842 with
no trend. "Keep the best-validation checkpoint" is selection on noise against a curve like that.

Every final model retrained at seeds 1, 2, 3 under its shipped configuration; the original seed-42
run is the fourth sample. Aggregate with `python -m experiments.seed_variance`.

| Task | Test accuracy | Macro-F1 | Shipped checkpoint (seed 42) |
|------|---------------|----------|------------------------------|
| Emotion | 0.6328 ± 0.0027 | 0.5953 ± 0.0093 | 0.6344 (+0.62 sd) |
| Fatigue | 0.6995 ± 0.0807 | 0.6895 ± 0.0845 | 0.8165 (+1.45 sd) |
| Pain | 0.8974 ± 0.0377 | 0.8255 ± 0.0329 | 0.9103 (+0.34 sd) |

| Task | seed 1 | seed 2 | seed 3 | seed 42 | range |
|------|--------|--------|--------|---------|-------|
| Emotion | 0.6340 | 0.6339 | 0.6287 | 0.6344 | 0.0057 |
| Fatigue | 0.6837 | 0.6638 | 0.6338 | 0.8165 | **0.1827** |
| Pain | 0.8974 | 0.8462 | 0.9359 | 0.9103 | 0.0897 |

**The mean is the headline; the shipped checkpoint is not.** `checkpoints/fatigue_best.pth` is the
best of four draws, 1.45 sd above the mean. Quoting 0.8165 as "the drowsiness accuracy" would be
cherry-picking.

Emotion is genuinely stable, so its single-run number was always sound — though its *per-class*
recalls are not: `angry` ranges 0.414–0.602 and `neutral` 0.483–0.697 while total accuracy holds to
±0.003. The model reshuffles which classes it fails on without changing how often it fails.

Fatigue's `best_val` spans 0.649–0.842 and its test accuracy spans 0.634–0.817, and the two do not
move together — validation carries no information about test on this dataset. Its Drowsy recall
runs 0.617→0.945 while Non-Drowsy runs 0.764→0.426, in opposite directions: each seed picks a
different operating point on one trade-off curve rather than finding a better model. Combined with
epoch-1 memorisation and the −0.2070 dimming collapse, the reading is that `DrowsinessNet` learns
per-subject appearance on DDD, not drowsiness.

n = 4. Enough to establish that fatigue's variance is an order of magnitude above emotion's and to
disqualify the pain CNN against HOG+SVM. Not enough for a confidence interval, and none is claimed.

### 4.9 Throughput

```bash
python -m experiments.benchmark_fps       # writes results/fps_benchmark.json
```

1280×720, RTX 3050 6 GB Laptop, torch 2.6.0+cu124, 200 iterations over a cached frame. Cached
rather than live because `cv2.VideoCapture` blocks on the sensor — a webcam loop measures the
webcam, not the pipeline.

| Configuration | FPS | mean ms | p50 | p95 |
|---|---|---|---|---|
| Full pipeline (3 models + mesh + PERCLOS) | 15.3 | 65.4 | 64.8 | 79.1 |
| 3 models, no PERCLOS | 18.2 | 55.1 | 53.8 | 70.5 |
| Emotion only | 36.6 | 27.3 | 26.6 | 31.4 |
| Face detection only | 51.2 | 19.5 | 19.5 | 21.7 |

**The old "~50 FPS on an RTX 3050" is the detection-only row.** It never described the system as
documented. Incremental costs: detection 19.5 ms, emotion +7.8, fatigue and pain together +27.7,
face mesh +10.3. `DrowsinessNet` alone outweighs everything else, and §4.1 finds it
*behind* a per-person threshold that costs nothing beyond landmarks the mesh row already pays for.

15.3 FPS is adequate for PERCLOS, which integrates over 30 seconds, and choppy as a live demo.
Rows are cumulative toggles, not an independent profile — each is "throughput with this enabled".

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
so the ratio is wrong by roughly that factor and *varies with camera resolution*. `medisight/perclos.py`
multiplies by `(w, h)` first. `tests/test_medisight.py` asserts the same face at 640×480 and 1280×720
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
