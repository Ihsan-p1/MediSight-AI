# MediSight-AI: Project Report

> **Status.** Numbers below are measured, not projected. They come from a single resumable sweep
> (`scripts/run_sweep.py`, 28 recorded steps, 132 min of measured step time on one RTX 3050) plus a
> four-seed repeat of every final model. **For drowsiness, §4.2a is newer and wins:** all 28 people
> were tested once, and the network scores 0.5655, not 0.6995.
> `UPGRADE.md` tracks what is fixed, what is verified, and what is still owed.

---

## 1. Summary

MediSight-AI performs real-time facial analysis from a webcam across three learned signals —
emotion (7-class), drowsiness (binary) and a pain proxy (3-class) — plus one classical,
training-free temporal signal, PERCLOS.

The interesting content of this project is not the accuracy figures. It is what happened when the
figures were checked. Three headline results, all of which contradict what the project claimed
before the audit:

| | Was claimed | Actually measured |
|---|---|---|
| Drowsiness | 99.97 % | 0.6995 ± 0.0807 on four people; **0.5655 on all 28** (§4.2a) |
| Pain proxy | 100 % | 0.8974 ± 0.0377 |
| Emotion | 65.91 % | 0.6328 ± 0.0027 |

The drowsiness and pain figures collapsed because the test set was leaking. The emotion figure was
roughly right, and is the only one that survived contact with a clean split. Two further findings
came out of the checking rather than the training: a HOG + LinearSVC baseline **beats** the pain
CNN, and the drowsiness model's score varies by 18 accuracy points across random seeds — enough
that a single-run number for it means nothing at all. A third came out of the baselines: the
drowsiness CNN **loses** to a one-line eye-aspect-ratio threshold, which requires no training
whatsoever, once that threshold is allowed to calibrate per person — 0.6895 ± 0.0845 against
**0.7604** (§3.1a). On those four people it leads every *global* EAR threshold, by at most 1.07
standard deviations; over all 28 it loses to those as well (§4.2a).

A fourth arrived from re-measuring the one performance claim that had never been re-checked: the
published "~50 FPS" turns out to be the **face-detection-only** figure. The full pipeline runs at
**15.3 FPS** on the same GPU (§4.8).

A fifth was found by auditing this document rather than the models. The EAR baseline capped itself
at 3000 images and took them as `range(3000)` — a contiguous head of a split sorted by class and
subject, i.e. one driver out of four. Every EAR number in the first version of §3.1 was one driver
against one driver, and two conclusions drawn from them were wrong in opposite directions. §3.1
records what changed. The bug is the same category as the leaked split this project was rebuilt to
remove, which is the argument for auditing conclusions and not only code.

A sixth came from auditing the *fix* to the fifth. Having re-measured the global EAR threshold, this
report concluded that `closure_ratio = 0.75` was confirmed — from a quotient that divides by a
percentile pooled over four drivers, while `PerclosTracker` divides by one person's. They are
different quantities. Measured per person the ratio is 0.902, the shipped 0.75 bought nothing over
not calibrating at all, and correcting it moved the fatigue verdict from "the CNN wins narrowly" to
"the CNN loses" (§3.1a).

A seventh came from auditing the sixth, and is the smallest and most specific of them. The corrected
ratio was first measured against each driver's percentile over *all* their frames, closed eyes
included, while `PerclosTracker` estimates it from a window the user is told to keep their eyes open
for. Two denominators, one constant: 0.9455 against all frames, 0.9148 against open-eye frames. The
first shipped for one revision and set every threshold about 3 % high, costing 0.0294 macro-F1 —
small next to the 0.1510 the correction gains, but the whole point of §3.1a is that the denominator
is which quantity you are measuring, so getting it wrong twice in a row would be the same mistake.

**One pattern runs through all of them.** Three times now a model has been declared the winner and
then lost once its baseline was measured properly: pain to HOG + LinearSVC, fatigue to a calibrated
EAR threshold, and — in the same comparison, three revisions running — the fatigue verdict moved
every time the *baseline's* measurement improved, while the CNN itself never changed. None of the
three was found by improving a model. All three were found by distrusting the number the model was
being compared against. Whatever this project has learned, that is the transferable part.

## 2. What went wrong, and how it was found

### 2.1 The test set was leaking

`medisight/dataset_loader.py` split DDD and CK+ with `random_split` over an `ImageFolder`. DDD is **video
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
Subject-disjoint split: 28 subjects -> 20 train / 4 val / 4 test (28913/6351/6529 images)   # DDD
Subject-disjoint split: 98 subjects -> 68 train / 15 val / 15 test (354/78/78 images)       # CK+
```

Both banners were verified against the real filenames before any training: all 41 793 DDD paths
parse, yielding 28 subjects (A–Y plus ZA, ZB, ZC), with zero unparsed. Disjointness is asserted in
`_group_split` and tested in `tests/test_medisight.py`.

**Emotion is the exception, and is described as such.** FER2013 ships no subject identifiers at
all, so subject overlap there cannot be checked in either direction. The runs use the official
train/test partition and every table says exactly that — *not* "subject-disjoint", which would
claim a guarantee nobody verified.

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

`medisight/perclos.py` implements Eye Aspect Ratio (Soukupová & Čech, 2016) over the face mesh:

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

**Per-person calibration, and the number that went against it.** Baseline EAR varies substantially
between people. A fixed 0.21 is wrong for someone by construction: a narrow-eyed person reads as
permanently drowsy, a wide-eyed one never triggers. The tracker learns each person's open-eye
baseline over ~60 frames (75th percentile, so a blink during calibration does not poison it) and
sets `threshold = 0.75 × baseline`. The fixed-threshold variant was to be evaluated head-to-head so
that the choice rested on a number rather than an assertion.

It does now — and the first version of this section got the answer wrong, for a reason worth
recording, because it is the same reason the whole project was rebuilt.

**The sampling bug.** The EAR baseline capped itself at 3000 images to keep MediaPipe's per-image
cost down, and took them as `range(3000)` — a contiguous head of the split. `ImageFolder` sorts by
class and the subject-disjoint split hands out whole subjects, so index order is
(subject, class)-clustered. The first 3000 of DDD's 6529 test frames are driver A (2663) plus a
slice of driver O (337): one person, not the four the split contains, with the class balance shifted
from 54.5/45.5 to 58.3/41.7. The validation head was the same shape — ZB plus a sliver of ZA. Every
EAR number was measured on one driver against one driver, and compared against a `DrowsinessNet`
scored on all four.

`evaluate.robustness_sweep` had already fixed exactly this bug for its own subset, with a comment
explaining why, and there is a test guarding it. The fix was never carried across to the baselines.
There is now a `subsample_indices` helper both use, and a test for that too.

**What the corrected numbers say.** Full splits, no cap: 6351 validation and 6529 test frames,
MediaPipe finding a face in every one. `experiments/ear_threshold.py` sweeps 200 thresholds on
validation and scores the winner once on test; sweeping on test and quoting the peak would report
the best of 200 tries as if it were one.

| Threshold | Chosen from | Test accuracy | Test macro-F1 |
|---|---|---|---|
| 0.2015 | `0.75 ×` p75 of **test itself** (self-calibrating) | 0.5941 | 0.5679 |
| 0.2083 | fitted on validation (best there: 0.6484) | 0.6128 | 0.5954 |
| 0.2100 | literature, no data seen | 0.6151 | 0.5993 |
| **0.2145** | **`0.75 ×` p75 of validation** | **0.6202** | **0.6094** |
| 0.2284 | *(diagnostic)* test's own optimum | 0.6298 | 0.6294 |

**Read the ordering carefully — it is weaker than it looks.** `0.75 × p75` transferred from
validation (0.6094) does come out ahead of the flat literature 0.21 (0.5993) and of a threshold
fitted directly on validation (0.5954), and that does overturn the earlier verdict, which was
measured on one driver. But every candidate in the table sits on the *rising* side of the pooled
curve — the test optimum is 0.2284, above all four honest choices — so the largest candidate wins
by arithmetic, and the ranking is exactly the ranking by magnitude. Which candidate is largest is a
property of the subject mix, not of the rule: the one-driver run put the pooled optimum at 0.2134
with the formula at 0.1778, and the formula lost. Per test driver the gap over the literature
constant is +0.0097 (sd 0.0040, positive for all four); consistent in sign, but four subjects cannot
push a sign test below p = 0.0625, and the sign flips on the validation drivers, two of whose own
optima (0.1860, 0.2070) lie below both candidates. Call it small and consistent, not a verdict on
the formula.

**The pooled quotient is not `closure_ratio`, and is not stable as a quotient either.** Dividing
validation's best threshold by validation's 75th percentile gives 0.2083 / 0.2860 = 0.7285, which
looks like confirmation of the invented 0.75. The same quotient on test is 0.2284 / 0.2687 =
**0.8502**. Quoting only the first would pick the convenient side of a 17 % spread. The deeper
problem is that this quotient answers a different question from the one `PerclosTracker` asks: it
divides by a percentile pooled over four drivers, while the tracker divides by *one person's*
percentile. The gap is in the numerator, and §3.1a's table shows it (in its all-frame column, which
is the one comparable to a pooled percentile): the four validation drivers'
own 75th percentiles average 0.2739 against the pool's 0.2860, so the denominator transfers within
4 %, but their own best thresholds average 0.2592 against 0.2083 for the best shared one — a 20 %
gap, because a single threshold has to trade a wide-eyed driver's recall against a narrow-eyed
driver's precision and settles below what any of them would choose alone.

### 3.1a The per-person measurement, and a constant that was wrong

`experiments/perclos_ratio.py` measures the quantity `closure_ratio` actually is: for each driver,
that driver's own best threshold divided by that driver's own 75th-percentile EAR. Nothing here
needs temporal data — only the frames already collected, grouped by subject.

The percentile is taken over that driver's **open-eye frames**, because that is the denominator the
runtime path produces: `scripts/demo.py` prints *"C - Recalibrate EAR baseline (keep eyes open, then
press)"*, and `_maybe_calibrate` takes the 75th percentile of whatever those 60 frames contained. It
sits above the all-frame percentile, which the closed-eye frames drag down, by between 1.8 % (ZB)
and 6.4 % (K). Both are tabulated because §3.1's pooled quotient has an all-frame denominator and
the two can only be compared on the same footing.

| Split | Driver | Frames | p75 open-eye | p75 all | Own optimum | Own macro-F1 | Own ratio | ÷ p75 all |
|---|---|---|---|---|---|---|---|---|
| val | C | 735 | 0.3905 | 0.3863 | 0.3710 | 0.5263 | 0.9502 | 0.9605 |
| val | P | 1153 | 0.2107 | 0.1923 | 0.1860 | 0.8087 | 0.8826 | 0.9673 |
| val | ZA | 1675 | 0.2292 | 0.2263 | 0.2070 | 0.8009 | 0.9033 | 0.9149 |
| val | ZB | 2788 | 0.2957 | 0.2906 | 0.2730 | 0.6396 | 0.9233 | 0.9393 |
| test | A | 2663 | 0.2385 | 0.2333 | 0.2130 | 0.6963 | 0.8931 | 0.9132 |
| test | K | 1168 | 0.3400 | 0.3195 | 0.2700 | 0.8670 | 0.7941 | 0.8451 |
| test | O | 1768 | 0.3145 | 0.3032 | 0.2890 | 0.8860 | 0.9189 | 0.9533 |
| test | U | 930 | 0.2641 | 0.2580 | 0.2510 | 0.7016 | 0.9504 | 0.9728 |

Two facts fall out, and they point in opposite directions for the two constants.

**The threshold does not transfer between people.** Best thresholds span 0.186 to 0.371 — a factor
of two across eight drivers — so no single global value can serve them. That is the honest version
of the claim an earlier draft made and then withdrew: the withdrawal was correct (the evidence then
was one driver against one driver), but the claim itself survives on eight.

**The ratio does transfer.** Own-ratio spans 0.794 to 0.950, mean **0.902**, sd 0.050. It is the
stable quantity, which is exactly what a per-person calibration rule needs — and it is nowhere near
the 0.75 that shipped. Fitting the mean on the four *validation* drivers gives 0.9148 and leaves the
test drivers untouched by the fit. Scored on them, pooled over all 6529 test frames, every per-person
row multiplying that driver's open-eye percentile:

| Scheme | Test accuracy | Test macro-F1 |
|---|---|---|
| global, literature 0.21 | 0.6151 | 0.5993 |
| per-person `0.75 ×` own p75 — *what shipped* | 0.6231 | 0.6013 |
| global, `0.75 ×` p75 of the validation pool | 0.6202 | 0.6094 |
| per-person `0.9455 ×` own p75 — *ratio fitted on all frames* | 0.7416 | 0.7310 |
| **per-person `0.9148 ×` own p75 — fitted on validation drivers** | **0.7628** | **0.7604** |
| *(oracle)* per-person, each driver's own optimum | 0.7813 | 0.7801 |

The shipped calibration **bought nothing** — 0.6013 against 0.6094 for not calibrating, a whisker
below on macro-F1 and a whisker above on accuracy, which is to say indistinguishable. The design was
never the problem: with the ratio measured instead of invented, per-person calibration gains 0.1510
macro-F1 over the best global threshold and closes 88 % of the distance to a per-driver oracle.
`medisight/perclos.py` now defaults to `DEFAULT_CLOSURE_RATIO = 0.9148`.

The fourth row prices the denominator. 0.9455 is the same fit taken against all-frame percentiles;
multiplied by the open-eye baseline the tracker measures, it sets every threshold about 3 % high,
over-flags Drowsy and returns 0.0294 of the gain. It shipped for one revision.

**One driver is weakly identified.** C's own curve peaks at macro-F1 0.5263 and is bimodal: the
macro-F1 argmax is 0.3710 (ratio 0.9502) but the accuracy argmax is 0.3100 (ratio 0.802). C's
contribution to the fitted mean therefore depends on which objective is maximised, so the sd 0.0288
across the four validation drivers is a lower bound on the uncertainty in the constant, not a
measurement of it. The verdict below does not turn on this — the whole 0.79–0.95 range of measured
ratios stays far from 0.75 — but the constant is not pinned to four decimal places.

This also reframes §4.2b. The 0.6294 ceiling reported there is not "the best EAR can do" — it is the
best *one threshold for four different people* can do. Driver O alone reaches 0.8860 at its own
threshold and scores 0.4738 at the global one.

**What is still not measured.** The tracker estimates the percentile from `calibration_frames` = 60,
not the ~900 open-eye frames per driver used above. Resampling 60 random open-eye frames per driver,
400 draws, costs almost nothing: 0.7605 ± 0.0039, 5th–95th 0.7535–0.7668, worst draw 0.7488 — still
far above every global row. But a real calibration window is 60 *consecutive* frames, and those are
correlated, so a window opening mid-yawn stays unlucky for its whole length in a way random
resampling cannot reproduce. That residual, and PERCLOS itself, still need a temporal recording per
individual.

**What survives from the earlier version.** Self-calibration — taking the percentile from the very
split being scored — is the worst row in the global table at 0.5679. That was `baseline_ear`'s
default, and it is what the original "calibrated loses to fixed" finding actually measured. The
finding was right about that variant and wrong to generalise it to the formula. The default is now
0.21, with the self-calibrating variant behind `--ear_calibrate`.

Either way, a single *global* threshold — however tuned — tops out at 0.6298 accuracy / 0.6294
macro-F1 even when allowed to cheat and read the test labels. That is not a limit of single-frame
EAR, only of asking four different pairs of eyes to share one number: §3.1a lifts the same frames to
0.7604 by giving each driver its own threshold. PERCLOS is still worth having, because a temporal
window supplies what any single frame cannot, but it does not owe its case to this ceiling.

### 3.2 A shared representation — making "multi-modal" true

The system was described as multi-modal but was three independent classifiers sharing a face
detector: no shared representation, no fusion. `MultiTaskNet` is one MobileNetV2 encoder with three
heads (7 / 2 / 3), trained with round-robin batches — each batch drawn from one dataset, updating
the shared encoder and that task's head.

Measured, and needing no dataset: **2.72 M parameters against 5.89 M** for the three separate
models — a 54 % reduction — with one forward pass replacing three.

**Stated risk, and it came true.** Everything is standardised to 224×224 RGB, so FER2013 is
upsampled 4.7× from 48×48. That was flagged in advance as a possible cost, with the commitment
that a negative result would stay in the table. It is negative:

| Task | Separate | MultiTaskNet | Delta |
|------|----------|--------------|-------|
| emotion | 0.6344 | 0.5752 | −0.0592 |
| fatigue | 0.8165 | 0.5082 | −0.3083 |
| pain | 0.9103 | 0.9872 | **+0.0769** |

Sharing an encoder costs emotion 6 points and destroys fatigue, dropping it to 0.5082 — barely
above the 0.5450 majority-class rate, i.e. the shared encoder learns essentially nothing usable
for drowsiness. Only pain improves, which is the expected direction: pain has 354 training images
and is the one task with far too little data to learn its own representation, so it benefits from
features paid for by the other two.

The 54 % parameter reduction is real and the accuracy cost is real. **The separate models remain
the shipped default**, and `MultiTaskNet` is reported as a measured trade-off rather than an
improvement.

### 3.3 Baselines and ablations

Four baselines, all on the same test split as the models: majority class, HOG + LinearSVC,
fine-tuned ResNet18, and — for drowsiness — a plain EAR threshold. The ResNet18 row is the honest
test of whether the hand-rolled `EmotionNet` earns its place; the EAR row is the honest test of
whether `DrowsinessNet` beats classical geometry. Both were committed to the report whichever way
they fell, and one of them fell against the project (§4.2).

The ablation grid isolates augmentation, class weighting and pretraining. Every ablation is scored
per class as well as on accuracy, because the one question the grid exists to answer — whether
class weighting is worth it — is a question about minority recall, and a model that never predicts
`disgust` can still post a respectable accuracy.

### 3.4 Calibration

The demo prints "Drowsy 99.7 %". A softmax output is not a probability, and neural networks are
systematically overconfident (Guo et al., 2017). For an interface that invites a user to act on the
number, that is an ethical issue as much as a technical one.

`scripts/calibrate.py` fits a single temperature scalar on the validation set by LBFGS and reports Expected
Calibration Error before and after, with a reliability diagram. Because dividing logits by a
positive scalar is monotonic, no prediction can change — calibration costs exactly zero accuracy,
and a test asserts it.

### 3.5 Seed variance — added because the sweep demanded it

This was not in the original plan. It was added after the fatigue model's training history was
read rather than glanced at:

```
epoch  1  train_acc 0.9888   val_acc 0.5500   val_loss 3.03
epoch  6  train_acc 0.9975   val_acc 0.3382   val_loss 7.56
epoch 12  train_acc 0.9975   val_acc 0.8421   val_loss 0.70   <- checkpoint selected
epoch 15  train_acc 0.9991   val_acc 0.5139   val_loss 4.82
```

The model reaches 98.9 % training accuracy in **epoch one** and its validation accuracy then
oscillates between 0.338 and 0.842 with no trend. "Save the checkpoint with the best validation
accuracy" is a sound rule on a converging curve and pure selection-on-noise on this one. Any single
number reported from it inherits that noise without displaying it.

So every final model was retrained at seeds 1, 2 and 3 under its shipped configuration, with the
original seed-42 run joining them as a fourth sample. `experiments/seed_variance.py` aggregates the
four runs, reports mean ± standard deviation, and — the part that matters — flags any lead over a
baseline that fails to clear the spread.

## 4. Results

All figures below are on the clean splits described in §2.1. Reproduce with `python -m scripts.run_sweep`
(28 steps, resumable) followed by `python -m experiments.seed_variance`.

### 4.1 Headline accuracy, across four seeds

| Task | Test accuracy | Macro-F1 | Shipped checkpoint (seed 42) |
|------|---------------|----------|------------------------------|
| emotion | 0.6328 ± 0.0027 | 0.5953 ± 0.0093 | 0.6344 (+0.62 sd) |
| fatigue | 0.6995 ± 0.0807 | 0.6895 ± 0.0845 | 0.8165 (+1.45 sd) |
| pain | 0.8974 ± 0.0377 | 0.8255 ± 0.0329 | 0.9103 (+0.34 sd) |

**The mean is the headline, not the shipped checkpoint, and for drowsiness §4.2a replaces both.** `checkpoints/fatigue_best.pth`
scores 0.8165, the best of four draws and 1.45 standard deviations above the mean. Quoting it as
"the drowsiness accuracy" while the mean sits at 0.6995 would be cherry-picking, so this section
reports the mean and the checkpoint's own score is labelled as the maximum of four.

Per-seed detail, which is more revealing than the summary:

| Task | seed 1 | seed 2 | seed 3 | seed 42 | spread |
|------|--------|--------|--------|---------|--------|
| emotion | 0.6340 | 0.6339 | 0.6287 | 0.6344 | 0.0057 |
| fatigue | 0.6837 | 0.6638 | 0.6338 | 0.8165 | **0.1827** |
| pain | 0.8974 | 0.8462 | 0.9359 | 0.9103 | 0.0897 |

Emotion is genuinely stable — a 0.6 point range over four seeds — so its single-run number was
always trustworthy. Fatigue is not, and the reason shows up in the validation scores: fatigue's
`best_val` across seeds spans 0.649–0.842 while its test accuracy spans 0.634–0.817, and the two
do **not** move together. Across these four seeds validation accuracy did not track test accuracy,
which is what one expects when the splits hold different people and the model has
memorised per-subject appearance instead of learning signs of drowsiness.

The per-class recalls confirm it. Across seeds, fatigue's Drowsy recall runs 0.617 → 0.945 while
Non-Drowsy runs 0.764 → 0.426 — moving in opposite directions. Each seed is picking a different
operating point along one trade-off curve, not finding a better model.

Emotion shows a milder version of the same thing: aggregate accuracy is stable to ±0.003, but
`angry` recall ranges 0.414–0.602 and `neutral` 0.483–0.697. The model reshuffles *which* classes
it fails on from seed to seed while its total error stays fixed.

### 4.2 Baselines — where the project loses

Accuracy on the test split, and macro-F1 checked against the seed spread:

| Task | Majority | HOG+LinearSVC | ResNet18 | EAR @0.21 | Ours (seed 42) |
|------|----------|---------------|----------|-----------|----------------|
| emotion | 0.2471 | 0.3709 | 0.5841 | n/a | 0.6344 |
| fatigue | 0.5450 | 0.4357 | 0.5290 | 0.6151 | 0.8165 |
| pain | 0.5385 | **0.9872** | 0.8974 | n/a | 0.9103 |

Every capped baseline now draws a seeded random subset of its split rather than a contiguous head
(§3.1). That correction moved two cells materially: fatigue's HOG fell 0.6189 → 0.4357 once it
trained on all 20 subjects instead of the three at the front of the split, and fatigue's EAR fell
0.6380 → 0.6151 once it was scored on all four test drivers instead of one.

Macro-F1, with every lead tested against that task's standard deviation:

| Task | Ours | Best baseline | Lead | Verdict |
|------|------|---------------|------|---------|
| emotion | 0.5953 ± 0.0093 | ResNet18 0.5329 | +0.0624 | clears spread (6.7 sd) |
| fatigue | 0.6895 ± 0.0845 | EAR, per-person 0.7604 | **−0.0709** | **loses (0.84 sd)** |
| pain | 0.8255 ± 0.0329 | HOG+SVM 0.9784 | **−0.1530** | **loses, decisively** |

The fatigue rows of this section cover four test people; §4.2a has all 28, and there the network loses
to the global threshold too. Fatigue's baseline column changed meaning after §3.1a. Against the best *global* EAR threshold the
CNN leads by 0.0902 (1.07 sd); against per-person calibrated EAR it trails by 0.0709. Both rows are
below, because which one is fair is a real question and not one this table should settle silently.

Three things follow, and two of them are unflattering:

**HOG + LinearSVC beats the pain CNN, and it is not close.** A pre-deep-learning pipeline from the
2000s outscores `PainNet` by 15 macro-F1 points, far outside the seed spread. With 354 training
images across three classes, a CNN has nothing to learn a representation from, while a fixed
gradient-histogram descriptor needs no representation learning at all. Against ResNet18 the CNN's
lead is −0.0025 — inside the spread, so there is no measurable difference between them either.
The pain CNN is not justified by its own numbers.

**The drowsiness CNN loses to calibrated eye geometry.** On these four people, against every *global* EAR threshold the
CNN leads: +0.0902 over the literature 0.21 (1.07 sd), +0.0801 over the best transferred formula
(0.95 sd) — clearing the lenient 1 sd bar in one case and missing it in the other. Against EAR with
the per-person ratio of §3.1a it trails by 0.0709, or 0.84 sd the other way. A MobileNetV2 trained on
28 913 images from 20 drivers is beaten by one line of geometry plus a single constant fitted on four.

Quoted in standard deviations that verdict is sensitive to the denominator §3.1a spent a paragraph
on: against the same ratio fitted on all-frame percentiles it is 0.7310, a lead of 0.0415, or 0.49
sd — well inside the CNN's spread. The accuracy intervals stay disjoint in both cases, so "the
baseline wins" survives either way, but the sd figure does not, which is a reason to quote the
interval and to fit the ratio against the denominator the tracker actually produces.

The two are not measured with the same uncertainty, and it matters which. The CNN's ±0.0845 is a
*seed* spread: retrain it and this is how far the number moves. Per-person EAR has no seed; its
uncertainty is which frames were drawn (Wilson 95 % on accuracy: 0.7523–0.7729, against the CNN's
0.6882–0.7105 — disjoint) and how the 60-frame calibration window falls (±0.0039 over 400 resamples,
worst draw 0.7488, still ahead). Neither uncertainty rescues the CNN. What does
complicate the comparison is that the CNN needs no per-user setup and EAR needs a calibration window
— but `PerclosTracker` already runs that window, so the cost is paid either way.

This number has moved three times and it is worth being explicit about why. It was first reported as
"clears comfortably" against a self-calibrated EAR at 0.5093; then "no measurable lead, 0.62 sd"
against 0.6371; then 1.07 sd against 0.5993; and now negative against 0.7604. The first two moved
because of the EAR baseline's *sampling*; the last because the baseline was finally allowed to do
what `medisight/perclos.py` was designed to do. The CNN itself never changed. The pattern across all four
revisions is the same one: every time the baseline was measured more carefully, it got better.

**Emotion's win is solid.** `EmotionNet` beats a fine-tuned ResNet18 by 6.7 standard deviations,
so the hand-rolled architecture does earn its place — on the one task with enough data
(22 967 training images) for that question to have a meaningful answer. It is the only one of the
three whose architecture is vindicated by its own baselines.

### 4.2a Every person tested once

Everything above rests on four test people. `experiments/person_folds.py` deals the 28 people into
seven groups of four and trains seven networks with the settings of the final runs (15 epochs, seed
42). Each is tested on one group, picks its epoch on the next and learns from the other 20 people.
`experiments/ear_by_person.py` scores the eye measure on the same people: the share is fitted on the
others, and the person's level is the 75th percentile of all their frames, labels unread.

| Method | Accuracy, all frames | Macro-F1 | Mean over people | 95 % interval |
|---|---|---|---|---|
| eye measure | **0.7556** | **0.7556** | 0.742 | 0.676 to 0.804 |
| eye measure, fixed 0.21 for everybody | 0.6827 | 0.6735 | 0.692 | 0.618 to 0.762 |
| `DrowsinessNet` | 0.5655 | 0.5584 | 0.575 | 0.506 to 0.647 |
| always "drowsy" | 0.5347 | 0.3484 | 0.551 | 0.483 to 0.622 |

The intervals resample the 28 people, because frames of one person are near-duplicates. They treat
people as independent, although the four of one round share a network, and they do not cover the noise
of one training, which §4.1 shows to be large.

**On accuracy, the network is not shown to beat a constant answer.** Its lead over always answering
"drowsy" is 0.024 per person, interval -0.076 to 0.125. Its macro-F1 is higher, 0.5584 against 0.3484,
because it uses both answers. For 11 of 28 people it is wrong more often than right. Three of the seven
networks nearly collapsed to one answer: rounds 0, 5 and 6 call 91 %, 94 % and 89 % of the test frames
drowsy.

**The eye measure is better, with or without a look at the person first.** With each person's own level
it leads the network by 0.167 (0.078 to 0.259) and is better for 20 of 28. With the literature's 0.21
for everybody it leads by 0.117 (0.014 to 0.223).

**The leak alone gives the withdrawn score.** An eighth network, same code and settings but split at
random by frame, scores 0.9998: one error in 6270 frames. DDD is cut from the videos of the Real-Life
Drowsiness Dataset, whose participants labelled each whole video themselves
([Ghoddoosian et al., 2019](https://arxiv.org/abs/1904.07312)). A network that recognises the video
has the answer.

**Drivers A, K, O and U are not easier than the rest.** 0.574 of their frames are right here, 0.566 of
everybody's. In §4.1 the same four had a mean of 0.6995, and no seed was as low as 0.574. The training and validation people differ, and there is one
training per group instead of four. These causes have not been separated.

**What the eye measure still cannot do.** Its better version reads all frames of a person before judging
one, which a running system cannot. It scores 0.30 and 0.44 on the two people who have only drowsy frames, probably
because it never sees their eyes wide open. And the network gets no look at the person's other frames, so
part of the lead may come from that.

### 4.2b The global ceiling

**The 0.6294 "ceiling" was a ceiling on the wrong thing.** §3.1's exhaustive test-label sweep gives
0.6294 as the best any single *global* threshold can reach, and that was read as the limit of
single-frame EAR — the argument for both PERCLOS and the CNN. It is the limit of *one threshold
shared by four different people*. Per-driver optima reach 0.8860 (driver O) and 0.8670 (driver K),
and even a non-oracle per-person rule reaches 0.7604 on the same frames. The argument for a temporal
window survives on its own merits; the argument that single-frame EAR is exhausted does not.

### 4.3 Ablations (emotion)

Ablation runs use 8 epochs on 30 % of the train split, so they answer *relative* questions only —
their absolute accuracies are not comparable to §4.1.

| Run | Aug | Weights | Backbone | Val acc | Test acc | Macro-F1 | Disgust recall |
|-----|-----|---------|----------|---------|----------|----------|----------------|
| A | off | off | EmotionNet | 0.5371 | 0.5343 | 0.4784 | 0.1892 |
| B | on | off | EmotionNet | 0.5472 | 0.5548 | 0.4963 | 0.2072 |
| C | on | on | EmotionNet | 0.4641 | 0.4649 | 0.3801 | 0.3964 |
| D | on | on | ResNet18 | 0.4525 | 0.4604 | 0.3878 | 0.3964 |

**Augmentation helps** (A→B: +0.0205 accuracy, +0.0179 macro-F1). Small, consistent, kept.

**Class weighting was a mistake, and the grid is what caught it.** (The 15-epoch confirmation below
was re-run to produce its artifacts — `checkpoints/emotion_cw_best.pth` and
`results/emotion_cw_eval.json` — after an audit found the table quoting numbers whose run had been
overwritten. It reproduced to four decimal places.) C costs 9 accuracy points and
12 macro-F1 points against B, in exchange for nearly doubling `disgust` recall (0.2072 → 0.3964).
That is the trade weighting is supposed to make, so the question is whether the minority class
actually comes out ahead. It does not. Confirmed at full budget — 15 epochs, full data, the same
configuration the shipped model uses:

| emotion, 15 epochs, full data | acc | macro-F1 | disgust prec | disgust recall | disgust F1 |
|---|---|---|---|---|---|
| with `--class_weights` | 0.6098 | 0.5675 | 0.309 | 0.802 | 0.446 |
| without | **0.6344** | **0.6014** | 0.634 | 0.468 | **0.539** |

Weighting lifts disgust recall from 0.47 to 0.80, but precision collapses from 0.63 to 0.31 — the
model simply shouts "disgust" more often. Even `disgust`'s own F1 falls. Weighting loses on every
axis including the one it exists to win, so it was removed from the shipped emotion model.

It is applied **per task rather than globally**, because the argument is about imbalance severity,
not about weighting as a technique:

| Task | Imbalance | Weighted? | Why |
|------|-----------|-----------|-----|
| emotion | 5799 : 346 (16.8:1) | no | measured above — loses on every axis |
| fatigue | 3558 : 2971 (1.20:1) | no | weights would be near-identity anyway |
| pain | 42 : 27 : 9 (4.7:1) | yes | kept, but the 78-image test split is too small to measure the trade-off the way emotion's was |

The pain row is an admission, not a result: it is the configuration that shipped, and this project
does not have the data to say whether it is the right one.

**ResNet18 does not rescue it** (C→D: −0.0045 accuracy at 8 epochs). Pretrained ImageNet features
transfer poorly to 48×48 grayscale faces upsampled to 224×224.

### 4.4 Calibration

| Model | T | ECE before | ECE after | Accuracy change |
|-------|---|-----------|-----------|-----------------|
| emotion | 1.098 | 0.0365 | 0.0244 | 0 (asserted) |
| fatigue | 2.082 | 0.1512 | 0.1243 | 0 (asserted) |
| pain | 0.441 | 0.0704 | 0.0616 | 0 (asserted) |

Temperature scaling reduces ECE on all three at exactly zero accuracy cost, as the monotonicity
argument requires.

The temperatures are more interesting than the ECE deltas. Fatigue needs T = 2.08 — its logits
must be divided by two before its confidences mean anything, which is the numerical form of the
overconfidence already visible in §4.1. Pain needs T = 0.441, i.e. **below 1**: that model is
*under*-confident and calibration sharpens it. That is the opposite of the standard finding (Guo
et al., 2017), and the likely cause is the tiny saturated validation set — pain's `best_val` hits
1.0000 on three of four seeds, so the temperature is fitted against a set the model gets perfect.
The pain calibration number should be treated as unreliable for that reason.

That saturation is a second, independent instance of the §3.5 problem: on pain, checkpoint
selection by validation accuracy is choosing among ties, so it is arbitrary rather than noisy. Two
of the three tasks therefore have a model-selection criterion that is not doing its job.

### 4.5 Crop-padding sensitivity

`get_face_roi(padding=0.1)` was a guess that had never been checked against training-crop
tightness. It cannot be measured directly — FER2013 test images are 48×48 crops, far too small for
MediaPipe to detect a face in — so the test set is instead re-cropped synthetically and scored:

| Padding | −0.2 | −0.1 | +0 | +0.1 | +0.2 | +0.3 |
|---------|------|------|-----|------|------|------|
| Accuracy | 0.3727 | 0.5620 | 0.6344 | 0.5913 | 0.5095 | 0.4422 |

Crop mismatch matters a great deal: ±0.2 costs 26 and 12 accuracy points respectively.

**This curve does not name the correct padding, and the report does not pretend otherwise.** The
peak at +0 is an artifact of the method — 0 means "test image untouched", and the untouched images
already carry exactly the crop tightness the model trained on, so the peak is guaranteed to land
there by construction. The MediaPipe bounding box is a different reference frame from the FER2013
crop; nothing here maps between them.

What the curve *does* measure is asymmetry: **1.309 accuracy lost per unit of crop that is too
tight, against 0.641 per unit too loose** — being tight is roughly twice as costly. The actionable
conclusion is directional only: when uncertain, err loose. The current 0.1 is retained, now as a
documented choice rather than an unexamined guess.

### 4.6 Robustness

Accuracy deltas against clean, on a seeded random 2000-image subset:

| Perturbation | emotion | fatigue | pain |
|---|---|---|---|
| brightness ×0.7 | −0.0140 | **−0.2070** | −0.0513 |
| brightness ×1.3 | −0.0035 | −0.0685 | −0.0256 |
| contrast ×0.7 | −0.0145 | +0.0400 | +0.0128 |
| contrast ×1.3 | +0.0015 | −0.0585 | +0.0256 |
| rotation −15° | −0.0510 | −0.1495 | −0.0513 |
| rotation +15° | −0.0580 | −0.0200 | −0.1667 |
| blur σ=1.5 | **−0.2395** | −0.0655 | −0.0769 |

**The brightness rows are comparable across tasks now, and previously were not.** `_brightness`
applied `x + (f − 1) × 2.0` — an additive shift in *normalised* space. Emotion and pain normalise
with std 0.5 and fatigue with ImageNet's ≈0.225, so "×0.7" dimmed the first two by 0.30 of the pixel
range and fatigue by only 0.135. The column compared perturbations 2.2× apart in strength under one
label. It is now a true multiply in pixel space, so every task receives the same 30 % dimming.

The correction did not rescue fatigue — it deepened the contrast. Under *identical* dimming,
emotion loses 1.4 points, pain 5.1, and fatigue 20.7. That is a deployment problem rather than an
academic one: a drowsy driver at night is exactly the low-light case, and the model loses a fifth of
its accuracy there. Fatigue is also strongly asymmetric under rotation (−0.1495 vs −0.0200), another
sign it keys on incidental pose rather than eye state.

Emotion's failure mode is blur (−0.2395), unsurprising at 48×48 — blurring a thumbnail removes most
of what is there.

**These are deployment-condition results and nothing more.** They are not a fairness audit; see §5.

### 4.7 What is established without a dataset

| Claim | Status |
|-------|--------|
| MultiTaskNet parameter reduction (5.89 M → 2.72 M) | Measured |
| Subject-disjoint splitting produces disjoint splits | Tested |
| EAR is invariant to frame aspect ratio | Tested |
| PERCLOS of an all-closed window is 1.0 | Tested |
| Temperature scaling reduces ECE and preserves argmax | Tested |
| Gradients from any task reach the shared encoder | Tested |
| Rare classes receive larger loss weights | Tested |
| Robustness sampling draws a class-representative subset | Tested |
| Sweep resume re-runs on changed command or newer input | Tested |

87 tests, all passing, none requiring a dataset: `python -m unittest discover tests`.

### 4.8 Throughput

`experiments/benchmark_fps.py`, 1280×720 frames on an RTX 3050 6 GB Laptop, 200 iterations over a
cached frame. Timing a cached frame rather than a live camera is deliberate: `cv2.VideoCapture`
blocks on the sensor, so a webcam loop measures the webcam.

| Configuration | FPS | mean ms | p50 | p95 |
|---|---|---|---|---|
| Full pipeline | 15.3 | 65.4 | 64.8 | 79.1 |
| 3 models, no PERCLOS | 18.2 | 55.1 | 53.8 | 70.5 |
| Emotion only | 36.6 | 27.4 | 26.7 | 31.4 |
| Face detection only | 51.2 | 19.6 | 19.5 | 21.7 |

The previously published "~50 FPS on an RTX 3050" is the **detection-only** row, 51.2. It was
never the number for the system as described. Reading down the table: detection costs 19.6 ms,
emotion adds 7.8, fatigue and pain together add 27.7, the face mesh adds 10.3. `DrowsinessNet` —
MobileNetV2 at 224×224 producing two classes — is the single largest cost in the pipeline, and
§4.2 finds it *behind* a per-person EAR threshold that costs nothing beyond landmarks the mesh row
already pays for.

15.3 FPS is adequate for the drowsiness signal, which integrates over a 30-second PERCLOS window,
and visibly choppy as a live demo. This is a claim about compute only; a 30 FPS webcam is not the
constraint here.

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

**The drowsiness model does not generalise across people, and the number says so.** A 0.0807
standard deviation over four seeds, validation accuracy that does not track test accuracy, 98.9 %
training accuracy in epoch one, and a 20.7-point collapse under dimming are four views of the same
fact: `DrowsinessNet` is memorising per-subject appearance on DDD, not learning signs of
drowsiness. Its 0.6995 mean came from four people; over all 28 it is 0.5655, not shown to beat a constant answer
(§4.2a), and the PERCLOS path (§3.1) is the more defensible route to this signal.

**Crop padding is validated only directionally.** §4.5 establishes that mismatch is costly and
that being too tight costs roughly twice as much as being too loose, but the experiment
structurally cannot name the correct `get_face_roi` padding. The 0.1 remains a choice, not a
measurement.

**Two of three tasks have a model-selection criterion that does not work.** Fatigue selects
checkpoints off a validation curve that is pure noise; pain selects off one that saturates at
1.0000. Only emotion has a validation signal that means anything.

**Four seeds is a small sample, and for two tasks it is not the binding one.** Every ± figure here
is a sample standard deviation over n = 4 — enough to establish that fatigue's variance is an order
of magnitude above emotion's, not enough for a confidence interval on the seed distribution.

But seed spread only says how much a number moves on retraining. It says nothing about how much it
would move on a different test set of the same size, and for pain that is the larger uncertainty by
far. `experiments/seed_variance.py` now reports both:

| Task | Test images | Seed std | 95 % Wilson CI on accuracy | Binding uncertainty |
|---|---|---|---|---|
| emotion | 7178 | ±0.0027 | ±0.0111 | test-set size |
| fatigue | 6529 | ±0.0807 | ±0.0111 | seed choice |
| pain | **78** | ±0.0377 | **±0.0683** | test-set size |

Pain's verdicts therefore carry a caveat the others do not. A 15-point macro-F1 gap on 78 images is
about six images. "HOG + LinearSVC beats the pain CNN" clears both the seed spread and the interval
and stands; finer distinctions on that task do not.

## 6. Next

Fixing what §4 exposed, in descending order of how much the result would change:

1. **Fatigue.** Deduplicate near-identical DDD video frames so the training set stops being
   trivially memorisable, then add an LR schedule and early stopping so checkpoint selection has a
   real curve to select from. Judge it on all 28 people (§4.2a), where the score to beat is 0.7556.
2. **Pain.** HOG + LinearSVC currently outperforms the CNN by 15 macro-F1 points. Either ship the
   HOG pipeline for this task or obtain UNBC-McMaster; training a CNN on 354 images is not
   defensible on the evidence here.
3. **The per-person EAR path.** §3.1a settled the constant — 0.9148, fitted on the validation
   drivers, scoring 0.7604 on the held-out four against 0.6094 for the best global threshold — and
   in doing so moved this from "future work" to "the fatigue baseline now beats the fatigue CNN".
   What remains unmeasured is the *temporal* half: a real calibration window is 60 consecutive
   correlated frames, not 60 random ones, and PERCLOS needs ordered frames with timestamps. Both
   need a recorded clip per individual with ground-truth eye state, which is a data-collection task.
   With per-person EAR now the strongest fatigue model on this split, the honest next step is to
   ship it as the fatigue path and treat `DrowsinessNet` as the thing that has to justify itself.
4. **Seeds.** Train each of the seven rounds of §4.2a more than once; one training per round leaves its noise
   unmeasured.
5. **Throughput.** §4.8 puts the full pipeline at 15.3 FPS, with `DrowsinessNet` costing more than
   everything else combined. MobileNetV2 at 224×224 for a two-class output is the obvious thing to
   shrink, and §4.2 says that model is not earning its cost anyway.

A hosted demo is deliberately last: publishing an interface for numbers that are still moving
would be the same category of error this report documents.

## 7. Repository

<https://github.com/Ihsan-p1/MediSight-AI>
