"""
Test suite for MediSight-AI.

    python -m pytest tests            # if pytest is installed
    python -m unittest discover tests # stdlib only, no extra dependency
    python tests/test_medisight.py -v # direct, with per-test output

Everything here runs on CPU against synthetic fixtures in a temp directory. No
downloads, no GPU, no MediaPipe, no trained checkpoints. That is deliberate: these
tests have to be runnable by anyone who clones the repo, including on the machine where
the datasets do not exist.

The tests that matter most are the ones guarding invariants that are easy to break and
silent when broken:

  * EAR invariance to frame aspect ratio -- guards the denormalization fix. Delete the
    `* (w, h)` in medisight/perclos.py and this test goes red. Without it the bug is invisible:
    the demo still runs, the numbers are just quietly wrong and resolution-dependent.
  * Subject-disjoint splitting -- guards against the test-set leak that produced the
    99.97% fatigue figure.
  * Temperature scaling preserving argmax -- guards the claim that calibration costs
    no accuracy.
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
import unittest

# Runnable as `python tests/test_medisight.py` as well as through a discovery runner.
# Run directly, sys.path[0] is tests/, so the repository root has to be added by hand.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                          # noqa: E402
import torch                                                # noqa: E402

from medisight.paths import ROOT, results                    # noqa: E402


# =============================================================
# Fixtures
# =============================================================

def source(relpath):
    """
    Read one of this repository's own source files.

    Anchored to the repository root rather than the working directory: several tests
    below assert on the *text* of a module -- that a BGR->RGB conversion is still there,
    that a contiguous slice has not come back -- and a relative open() would make them
    pass vacuously by raising the wrong error, or fail for anyone running the suite from
    somewhere other than the root.
    """
    with open(os.path.join(ROOT, relpath), encoding="utf-8") as f:
        return f.read()

def synth_eye_landmarks(openness, w=640, h=480, cx=0.5, cy=0.5, half_w_norm=0.06):
    """
    Build a 478-row normalized landmark array whose true pixel-space EAR equals
    `openness`, at whatever (w, h) is requested.

    The eye is constructed in PIXEL space and then normalized, which is exactly the
    situation the real code faces. A correct EAR implementation recovers `openness`
    regardless of w and h; an implementation that forgets to denormalize does not.
    """
    from medisight.perclos import LEFT_EYE_EAR_IDX, RIGHT_EYE_EAR_IDX

    lm = np.zeros((478, 3))
    half_w_px = half_w_norm * w
    half_h_px = openness * half_w_px          # so vertical/horizontal ratio == openness

    for idx in (LEFT_EYE_EAR_IDX, RIGHT_EYE_EAR_IDX):
        p1, p2, p3, p4, p5, p6 = idx
        lm[p1] = [cx - half_w_norm, cy, 0.0]
        lm[p4] = [cx + half_w_norm, cy, 0.0]
        for upper, lower, dx in ((p2, p6, -half_w_norm / 3), (p3, p5, half_w_norm / 3)):
            lm[upper] = [cx + dx, cy - half_h_px / h, 0.0]
            lm[lower] = [cx + dx, cy + half_h_px / h, 0.0]
    return lm


def make_fixture_tree(root, n_emotion=8, n_subjects=8, n_per_subject=6):
    """Synthetic dataset matching the real directory layout and naming conventions."""
    from PIL import Image
    rng = np.random.default_rng(0)

    def put(path, size, gray):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arr = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        Image.fromarray(arr).convert("L" if gray else "RGB").save(path)

    # FER2013 layout: official train/ and test/, deliberately imbalanced
    emo = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    for split in ("train", "test"):
        for i, c in enumerate(emo):
            # disgust is the rare class, as in the real dataset
            k = 2 if c == "disgust" else n_emotion
            for j in range(k):
                put(f"{root}/emotion/{split}/{c}/im{j:04d}.png", 48, True)

    # DDD layout: subject letter prefix + frame number
    for cls in ("Drowsy", "Non Drowsy"):
        for s in range(n_subjects):
            for j in range(n_per_subject):
                subj = chr(ord("A") + s)
                put(f"{root}/fatigue/{cls}/{subj}{j:04d}.png", 32, False)

    # CK+48 layout: S###_###_########.png
    for cls in ("disgust", "sadness", "surprise"):
        for s in range(10, 10 + n_subjects):
            for j in range(n_per_subject):
                put(f"{root}/pain/processed_proxy/{cls}/S{s:03d}_006_{j:08d}.png", 48, True)


class FixtureCase(unittest.TestCase):
    """Base class that builds the synthetic dataset once for the whole class."""

    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="medisight_test_")
        make_fixture_tree(cls.root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)


# =============================================================
# 1. EAR / PERCLOS
# =============================================================

class TestEAR(unittest.TestCase):

    def test_open_eye_greater_than_closed(self):
        from medisight.perclos import eye_aspect_ratio
        open_ear = eye_aspect_ratio(synth_eye_landmarks(0.35), 640, 480)
        closed_ear = eye_aspect_ratio(synth_eye_landmarks(0.02), 640, 480)
        self.assertGreater(open_ear, closed_ear)
        self.assertGreater(open_ear - closed_ear, 0.1,
                           "open and closed EAR should be clearly separated")

    def test_ear_matches_constructed_ratio(self):
        from medisight.perclos import eye_aspect_ratio
        for openness in (0.05, 0.15, 0.25, 0.35):
            got = eye_aspect_ratio(synth_eye_landmarks(openness), 640, 480)
            self.assertAlmostEqual(got, openness, places=6)

    def test_ear_invariant_to_aspect_ratio(self):
        """
        THE denormalization guard.

        The same physical eye, captured at 640x480 and at 1280x720, must produce the
        same EAR. Normalized coordinates stretch differently at each aspect ratio, so
        an implementation that skips the `* (w, h)` step fails this by a wide margin.
        """
        from medisight.perclos import eye_aspect_ratio
        a = eye_aspect_ratio(synth_eye_landmarks(0.28, w=640, h=480), 640, 480)
        b = eye_aspect_ratio(synth_eye_landmarks(0.28, w=1280, h=720), 1280, 720)
        c = eye_aspect_ratio(synth_eye_landmarks(0.28, w=800, h=800), 800, 800)
        self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(a, c, places=6)

    def test_single_eye_selection(self):
        from medisight.perclos import LEFT_EYE_EAR_IDX, RIGHT_EYE_EAR_IDX, eye_aspect_ratio
        lm = synth_eye_landmarks(0.3)
        left = eye_aspect_ratio(lm, 640, 480, indices=LEFT_EYE_EAR_IDX)
        right = eye_aspect_ratio(lm, 640, 480, indices=RIGHT_EYE_EAR_IDX)
        self.assertAlmostEqual(left, 0.3, places=6)
        self.assertAlmostEqual(right, 0.3, places=6)

    def test_degenerate_landmarks_do_not_crash(self):
        from medisight.perclos import eye_aspect_ratio
        self.assertEqual(eye_aspect_ratio(np.zeros((478, 3)), 640, 480), 0.0)

    def test_rejects_too_few_landmarks(self):
        from medisight.perclos import eye_aspect_ratio
        with self.assertRaises(ValueError):
            eye_aspect_ratio(np.zeros((68, 2)), 640, 480)


class TestPerclos(unittest.TestCase):

    def _tracker(self, **kw):
        from medisight.perclos import PerclosTracker
        return PerclosTracker(window_seconds=10.0, calibration_frames=30, **kw)

    def test_all_closed_window_is_one(self):
        t = self._tracker(fixed_threshold=0.21)
        for i in range(50):
            t.update(0.05, timestamp=i / 30.0)
        self.assertAlmostEqual(t.perclos, 1.0, places=6)

    def test_all_open_window_is_zero(self):
        t = self._tracker(fixed_threshold=0.21)
        for i in range(50):
            t.update(0.33, timestamp=i / 30.0)
        self.assertAlmostEqual(t.perclos, 0.0, places=6)

    def test_half_closed_window_is_half(self):
        t = self._tracker(fixed_threshold=0.21)
        for i in range(100):
            t.update(0.05 if i % 2 == 0 else 0.33, timestamp=i / 30.0)
        self.assertAlmostEqual(t.perclos, 0.5, places=6)

    def test_window_evicts_old_samples(self):
        t = self._tracker(fixed_threshold=0.21)
        for i in range(100):                       # 100 closed frames at t=0..10s
            t.update(0.05, timestamp=i / 30.0)
        self.assertAlmostEqual(t.perclos, 1.0, places=6)
        for i in range(300):                       # then 10s of open frames
            t.update(0.33, timestamp=10.0 + i / 30.0)
        self.assertAlmostEqual(t.perclos, 0.0, places=6,
                               msg="closed frames outside the window must be evicted")

    def test_calibration_learns_personal_baseline(self):
        t = self._tracker()
        self.assertFalse(t.is_calibrated)
        for i in range(30):
            t.update(0.40, timestamp=i / 30.0)     # a wide-eyed person
        self.assertTrue(t.is_calibrated)
        self.assertAlmostEqual(t.baseline_ear, 0.40, places=3)
        from medisight.perclos import DEFAULT_CLOSURE_RATIO
        self.assertAlmostEqual(t.threshold, DEFAULT_CLOSURE_RATIO * 0.40, places=3)

    def test_calibration_is_robust_to_blinks(self):
        """A couple of blinks during calibration must not drag the baseline down."""
        t = self._tracker()
        for i in range(30):
            ear = 0.05 if i in (7, 19) else 0.40
            t.update(ear, timestamp=i / 30.0)
        self.assertGreater(t.baseline_ear, 0.35)

    def test_calibration_adapts_to_different_people(self):
        """
        The whole argument for calibrating instead of hardcoding 0.21: a narrow-eyed
        person sitting at 0.24 baseline must not read as permanently drowsy.
        """
        narrow = self._tracker()
        for i in range(30):
            narrow.update(0.24, timestamp=i / 30.0)
        # Their normal open eye is above their own threshold...
        self.assertLess(narrow.threshold, 0.24)
        # ...but would have been below a fixed 0.21 threshold's comfort margin.
        state = narrow.update(0.24, timestamp=2.0)
        self.assertFalse(state["eyes_closed"])

    def test_fixed_threshold_skips_calibration(self):
        t = self._tracker(fixed_threshold=0.21)
        self.assertTrue(t.is_calibrated)
        self.assertEqual(t.threshold, 0.21)

    def test_recalibrate_clears_baseline(self):
        t = self._tracker()
        for i in range(30):
            t.update(0.40, timestamp=i / 30.0)
        self.assertTrue(t.is_calibrated)
        t.recalibrate()
        self.assertFalse(t.is_calibrated)

    def test_blink_counting(self):
        t = self._tracker(fixed_threshold=0.21)
        ts = 0.0
        for _ in range(3):                          # three discrete blinks
            for _ in range(5):
                t.update(0.33, timestamp=ts); ts += 1 / 30
            for _ in range(3):
                t.update(0.05, timestamp=ts); ts += 1 / 30
        t.update(0.33, timestamp=ts)                # close the final blink
        self.assertEqual(t.blink_count, 3)

    def test_empty_window_is_zero_not_error(self):
        t = self._tracker(fixed_threshold=0.21)
        self.assertEqual(t.perclos, 0.0)
        self.assertFalse(t.state()["drowsy"])

    def test_classify_frame(self):
        from medisight.perclos import classify_frame
        self.assertEqual(classify_frame(0.05, 0.21), "Drowsy")
        self.assertEqual(classify_frame(0.33, 0.21), "Non Drowsy")

    def test_closure_ratio_default_is_the_per_person_measurement(self):
        """
        The default must be the per-person ratio fitted against the OPEN-EYE percentile
        this class estimates (0.9148, from the DDD validation drivers). Two other numbers
        are wrong here and both have shipped: 0.75, a global threshold divided by a POOLED
        percentile, which scored 0.6013 macro-F1 on the test drivers against 0.6094 for not
        calibrating at all; and 0.9455, the same per-person fit taken against an all-frame
        percentile, which sets thresholds ~3 % high and scores 0.7310 against 0.7604.
        See experiments/perclos_ratio.py and docs/UPGRADE.md 4.3.
        """
        from medisight.perclos import DEFAULT_CLOSURE_RATIO, PerclosTracker
        self.assertAlmostEqual(DEFAULT_CLOSURE_RATIO, 0.9148, places=4)
        self.assertEqual(PerclosTracker().closure_ratio, DEFAULT_CLOSURE_RATIO)

    def test_closure_ratio_matches_the_measured_open_eye_fit(self):
        """
        The shipped constant and the measurement must not drift apart, and the measurement
        must be the one whose denominator matches `_maybe_calibrate`. That method takes the
        75th percentile of whatever the calibration window contained, and the demo tells
        the user to keep their eyes open for it, so the fit has to use an open-eye
        percentile too. Fitting against all frames gives 0.9455 -- recorded in the same
        file, and deliberately not what ships.
        """
        import json
        import os
        from medisight.perclos import DEFAULT_CLOSURE_RATIO
        if not os.path.exists(results("perclos_ratio.json")):
            self.skipTest("results/perclos_ratio.json not present -- run the experiment")
        m = json.load(open(results("perclos_ratio.json")))
        self.assertEqual(m["open_eye_class"], "Non Drowsy")
        self.assertAlmostEqual(m["fitted_ratio"], DEFAULT_CLOSURE_RATIO, places=4)
        self.assertNotAlmostEqual(m["fitted_ratio_all_frames"], DEFAULT_CLOSURE_RATIO,
                                  places=3)
        # Every driver's open-eye percentile is above their all-frame one, so every
        # open-eye ratio is below its all-frame twin. If this ever flipped, the two
        # denominators would have been swapped somewhere.
        for split in m["per_subject"].values():
            for s, r in split.items():
                self.assertGreater(r["p75_open"], r["p75_all"], msg=f"driver {s}")
                self.assertLess(r["own_ratio"], r["own_ratio_all_frames"], msg=f"driver {s}")


class TestPooledVersusPerPersonRatio(unittest.TestCase):
    """
    Why `perclos_ratio.py` exists, on synthetic data where the answer is known.

    Two people whose EAR distributions differ only by a scale factor have the SAME
    per-person ratio -- it is scale-invariant by construction -- which is what makes it a
    sensible thing to hardcode. One shared threshold cannot serve both, which is what
    makes per-person calibration worth doing.
    """

    CLASSES = ["Drowsy", "Non Drowsy"]

    def _person(self, rng, scale, n=400):
        """Half open eyes, half closed, at `scale` times a reference person's EAR."""
        open_ = rng.normal(0.30 * scale, 0.03 * scale, n // 2)
        closed = rng.normal(0.18 * scale, 0.03 * scale, n // 2)
        ears = list(closed) + list(open_)
        labels = [0] * (n // 2) + [1] * (n // 2)      # 0 = Drowsy, matching CLASSES
        return ears, labels

    def test_the_ratio_is_scale_invariant_but_the_threshold_is_not(self):
        import numpy as np
        from experiments.perclos_ratio import own_optimum, p75

        rng = np.random.default_rng(0)
        a_ears, a_labels = self._person(rng, 1.0)
        b_ears, b_labels = self._person(rng, 1.5)

        a_opt = own_optimum(a_ears, a_labels, self.CLASSES)[0]
        b_opt = own_optimum(b_ears, b_labels, self.CLASSES)[0]
        # B is A stretched by 1.5, so their best thresholds differ by about that much...
        self.assertAlmostEqual(b_opt / a_opt, 1.5, delta=0.15)
        # ...while their ratios agree. That is what makes the ratio, and only the ratio,
        # worth hardcoding.
        self.assertAlmostEqual(a_opt / p75(a_ears), b_opt / p75(b_ears), delta=0.05)

    def test_one_shared_threshold_scores_worse_than_two_personal_ones(self):
        """The gain per-person calibration is after, isolated from any real data."""
        import numpy as np
        from experiments.perclos_ratio import own_optimum, p75, pooled_scores

        rng = np.random.default_rng(0)
        a_ears, a_labels = self._person(rng, 1.0)
        b_ears, b_labels = self._person(rng, 1.5)

        personal = pooled_scores(
            [(a_ears, a_labels, own_optimum(a_ears, a_labels, self.CLASSES)[0]),
             (b_ears, b_labels, own_optimum(b_ears, b_labels, self.CLASSES)[0])],
            self.CLASSES)[0]
        shared_best = own_optimum(a_ears + b_ears, a_labels + b_labels, self.CLASSES)[1]
        self.assertGreater(personal, shared_best + 0.05)

    def test_pooled_quotient_is_not_the_per_person_ratio(self):
        """
        On the real DDD splits these two numbers are 0.7285 / 0.8502 (pooled, and not even
        stable between splits) against 0.933 per person on the same all-frame denominator.
        They are different quantities and the first was used to justify the second for most
        of this project's life. The comparison uses `own_ratio_all_frames`, not the shipped
        `own_ratio`, because the pooled quotient's denominator is over all frames -- the
        point here is the numerator, and it should not be confounded with the denominator
        correction that `test_closure_ratio_matches_the_measured_open_eye_fit` covers.

        The gap is on the numerator: the pooled 75th percentile (0.2860 on validation) is
        close to the mean of the four drivers' own (0.2739), but the single best shared
        threshold (0.2083) sits well below the mean of their own optima (0.2592), because
        one threshold has to trade a wide-eyed driver's recall against a narrow-eyed
        driver's precision. This test pins the published numbers so the two cannot be
        conflated again.
        """
        import json
        import os
        for name in ("ear_threshold.json", "perclos_ratio.json"):
            if not os.path.exists(results(name)):
                self.skipTest(f"results/{name} not present -- run the experiment first")
        pooled = json.load(open(results("ear_threshold.json")))
        per_person = json.load(open(results("perclos_ratio.json")))

        self.assertIn("implied_pooled_ratio_val", pooled)
        self.assertIn("implied_pooled_ratio_test", pooled)
        ratios = [r["own_ratio_all_frames"] for split in per_person["per_subject"].values()
                  for r in split.values()]
        self.assertTrue(ratios, "no per-subject ratios recorded")
        mean_ratio = sum(ratios) / len(ratios)

        v, t = pooled["implied_pooled_ratio_val"], pooled["implied_pooled_ratio_test"]
        # It is not a constant: the same quotient on the two splits disagrees by ~17 %,
        # which is on its own enough to disqualify quoting either as "the ratio".
        self.assertGreater(abs(t - v) / min(t, v), 0.10)
        for name, value in (("val", v), ("test", t)):
            self.assertLess(value, mean_ratio,
                            msg=f"the pooled quotient on {name} is being reported as if "
                                "it were the per-person ratio; different quantities")
        self.assertAlmostEqual(per_person["current_default"], 0.9148, places=4)

    def test_pooling_groups_matches_scoring_them_together(self):
        """`pooled_scores` must build ONE confusion matrix, not average per-group scores."""
        import numpy as np
        from experiments.perclos_ratio import pooled_scores

        rng = np.random.default_rng(1)
        a_ears, a_labels = self._person(rng, 1.0)
        b_ears, b_labels = self._person(rng, 1.0)
        together = pooled_scores([(a_ears + b_ears, a_labels + b_labels, 0.24)],
                                 self.CLASSES)
        split = pooled_scores([(a_ears, a_labels, 0.24), (b_ears, b_labels, 0.24)],
                              self.CLASSES)
        self.assertEqual(together, split)

    def test_subject_groups_rejects_a_partial_ear_pass(self):
        """
        A capped EAR pass silently paired with full-split paths would mislabel every
        frame. That is C0h's failure mode; it has to be an error, not a shrug.
        """
        from experiments.perclos_ratio import subject_groups

        class FakeFolder:
            samples = [(f"A{i:04d}.png", 0) for i in range(10)]

        with self.assertRaises(RuntimeError):
            subject_groups(FakeFolder(), [0.3] * 4, [0] * 4)


# =============================================================
# 2. Subject parsing and split integrity
# =============================================================

class TestSubjectParsing(unittest.TestCase):

    def test_ckplus_filenames(self):
        from medisight.dataset_loader import subject_of
        self.assertEqual(subject_of("data/pain/processed_proxy/disgust/S010_006_00000017.png"),
                         "S010")
        self.assertEqual(subject_of("S125_003_00000012.png"), "S125")

    def test_ddd_style_alpha_prefix(self):
        from medisight.dataset_loader import subject_of
        self.assertEqual(subject_of("data/fatigue/Drowsy/A0001.png"), "A")
        self.assertEqual(subject_of("data/fatigue/Non Drowsy/b0042.png"), "B")

    def test_subject_directory(self):
        from medisight.dataset_loader import subject_of
        self.assertEqual(subject_of("data/x/subject_07/happy/img12.png"), "07")

    def test_class_folder_is_not_mistaken_for_subject(self):
        """'Drowsy' and 'surprise' are class names, not subject ids."""
        from medisight.dataset_loader import subject_of
        self.assertNotIn(subject_of("data/fatigue/Drowsy/A0001.png"), ("DROWSY", "D0"))
        self.assertEqual(subject_of("data/pain/processed_proxy/surprise/S011_1_2.png"),
                         "S011")

    def test_unparseable_returns_none(self):
        from medisight.dataset_loader import subject_of
        self.assertIsNone(subject_of("data/fatigue/Drowsy/frame_0001.png"))
        self.assertIsNone(subject_of("data/x/y/12345.png"))


class TestSplitIntegrity(FixtureCase):

    def test_fatigue_split_is_subject_disjoint(self):
        from medisight.dataset_loader import build_datasets, subject_of
        tr, va, te, classes, clean = build_datasets("fatigue", self.root, augment=False)
        self.assertTrue(clean, "subject parsing should succeed on the DDD-style fixture")

        def subjects(ds):
            return {subject_of(ds.base.samples[i][0]) for i in ds.indices}

        s_tr, s_va, s_te = subjects(tr), subjects(va), subjects(te)
        self.assertFalse(s_tr & s_va, "train/val share subjects -- this is the leak")
        self.assertFalse(s_tr & s_te, "train/test share subjects -- this is the leak")
        self.assertFalse(s_va & s_te, "val/test share subjects -- this is the leak")
        self.assertTrue(s_tr and s_va and s_te, "every split must be non-empty")

    def test_pain_split_is_subject_disjoint(self):
        from medisight.dataset_loader import build_datasets, subject_of
        tr, va, te, _, clean = build_datasets("pain", self.root, augment=False)
        self.assertTrue(clean)
        sets = [{subject_of(d.base.samples[i][0]) for i in d.indices}
                for d in (tr, va, te)]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])

    def test_split_is_deterministic(self):
        from medisight.dataset_loader import build_datasets
        a = build_datasets("fatigue", self.root, augment=False)[0].indices
        b = build_datasets("fatigue", self.root, augment=False)[0].indices
        self.assertEqual(a, b, "splits must be reproducible across runs")

    def test_no_sample_appears_twice(self):
        from medisight.dataset_loader import build_datasets
        tr, va, te, _, _ = build_datasets("fatigue", self.root, augment=False)
        allidx = list(tr.indices) + list(va.indices) + list(te.indices)
        self.assertEqual(len(allidx), len(set(allidx)))

    def test_unparseable_names_fall_back_and_flag_dirty(self):
        """
        If subject parsing fails, the split must be marked unclean rather than
        silently pretending to be subject-disjoint.
        """
        from medisight.dataset_loader import build_datasets
        from PIL import Image
        tmp = tempfile.mkdtemp(prefix="medisight_dirty_")
        try:
            for cls in ("Drowsy", "Non Drowsy"):
                d = os.path.join(tmp, "fatigue", cls)
                os.makedirs(d, exist_ok=True)
                for j in range(20):
                    # No subject information anywhere in the name.
                    Image.new("RGB", (32, 32)).save(os.path.join(d, f"frame_{j:05d}.png"))
            _, _, _, _, clean = build_datasets("fatigue", tmp, augment=False)
            self.assertFalse(clean,
                             "unparseable filenames must mark the split as leaked")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_emotion_uses_official_test_folder(self):
        from medisight.dataset_loader import build_datasets
        tr, va, te, classes, clean = build_datasets("emotion", self.root, augment=False)
        self.assertTrue(clean)
        self.assertEqual(len(classes), 7)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(te), 0)

    def test_subsample_shrinks_train_only(self):
        from medisight.dataset_loader import build_datasets
        full = build_datasets("emotion", self.root, augment=False)
        sub = build_datasets("emotion", self.root, augment=False, subsample=0.5)
        self.assertLess(len(sub[0]), len(full[0]))
        self.assertEqual(len(sub[1]), len(full[1]), "val must stay full size")
        self.assertEqual(len(sub[2]), len(full[2]), "test must stay full size")


# =============================================================
# 3. Class weighting
# =============================================================

class TestClassWeights(FixtureCase):

    def test_rare_class_gets_more_weight(self):
        from medisight.dataset_loader import build_datasets, class_weights
        tr, _, _, classes, _ = build_datasets("emotion", self.root, augment=False)
        w = class_weights(tr, len(classes))
        self.assertEqual(len(w), 7)
        disgust = classes.index("disgust")     # the rare class in the fixture
        happy = classes.index("happy")
        self.assertGreater(w[disgust].item(), w[happy].item(),
                           "the rare class must receive a larger loss weight")

    def test_weights_normalised_to_mean_one(self):
        """
        Keeps the loss scale constant when weighting is toggled, so the augmentation
        ablation is not confounded by an effective learning-rate change.
        """
        from medisight.dataset_loader import build_datasets, class_weights
        tr, _, _, classes, _ = build_datasets("emotion", self.root, augment=False)
        w = class_weights(tr, len(classes))
        self.assertAlmostEqual(w.mean().item(), 1.0, places=5)

    def test_balanced_data_gives_flat_weights(self):
        from medisight.dataset_loader import build_datasets, class_weights
        tr, _, _, classes, _ = build_datasets("pain", self.root, augment=False)
        w = class_weights(tr, len(classes))
        self.assertLess(w.std().item(), 0.5,
                        "roughly balanced classes should give roughly equal weights")


# =============================================================
# 4. Models
# =============================================================

class TestModels(unittest.TestCase):

    def test_existing_model_shapes(self):
        from medisight.models import DrowsinessNet, EmotionNet, PainNet
        gray = torch.randn(2, 1, 48, 48)
        rgb = torch.randn(2, 3, 224, 224)
        self.assertEqual(EmotionNet()(gray).shape, (2, 7))
        self.assertEqual(PainNet()(gray).shape, (2, 3))
        self.assertEqual(DrowsinessNet(pretrained=False)(rgb).shape, (2, 2))

    def test_multitask_returns_three_heads(self):
        from medisight.models import MultiTaskNet
        m = MultiTaskNet(pretrained=False)
        out = m(torch.randn(2, 3, 224, 224))
        self.assertEqual(out["emotion"].shape, (2, 7))
        self.assertEqual(out["fatigue"].shape, (2, 2))
        self.assertEqual(out["pain"].shape, (2, 3))

    def test_multitask_single_head(self):
        from medisight.models import MultiTaskNet
        m = MultiTaskNet(pretrained=False)
        self.assertEqual(m(torch.randn(2, 3, 224, 224), task="pain").shape, (2, 3))

    def test_multitask_shares_one_encoder(self):
        """
        The point of the whole exercise: one representation, not three. If the heads
        did not share an encoder this would be three models in a trenchcoat.
        """
        from medisight.models import MultiTaskNet
        m = MultiTaskNet(pretrained=False)
        enc = {id(p) for p in m.encoder.parameters()}
        for task in ("emotion", "fatigue", "pain"):
            head = {id(p) for p in m.heads[task].parameters()}
            self.assertFalse(enc & head, "head params must be distinct from encoder")
        self.assertGreater(len(enc), 0)

        feats = m.features(torch.randn(2, 3, 224, 224))
        self.assertEqual(feats.shape, (2, m.feat_dim))

    def test_multitask_is_smaller_than_three_separate_models(self):
        from medisight.models import DrowsinessNet, EmotionNet, MultiTaskNet, PainNet
        mt = sum(p.numel() for p in MultiTaskNet(pretrained=False).parameters())
        sep = sum(sum(p.numel() for p in m.parameters())
                  for m in (EmotionNet(), DrowsinessNet(pretrained=False), PainNet()))
        self.assertLess(mt, sep,
                        "sharing an encoder should cost fewer parameters than three models")

    def test_multitask_gradient_reaches_shared_encoder(self):
        """A pain batch must update the encoder, not just the pain head."""
        from medisight.models import MultiTaskNet
        m = MultiTaskNet(pretrained=False)
        out = m(torch.randn(2, 3, 224, 224), task="pain")
        out.sum().backward()
        grads = [p.grad for p in m.encoder.parameters() if p.grad is not None]
        self.assertTrue(grads, "no gradient reached the shared encoder")
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0
                            for p in m.heads["emotion"].parameters()),
                        "a pain batch must not update the emotion head")


# =============================================================
# 5. Multi-task loader
# =============================================================

class TestRoundRobin(FixtureCase):

    def test_yields_batches_from_every_task(self):
        from medisight.dataset_loader import get_multitask_dataloaders
        train, val, test, meta = get_multitask_dataloaders(
            self.root, batch_size=4, num_workers=0, pin_memory=False)
        seen = set()
        for i, (task, x, y) in enumerate(train):
            seen.add(task)
            self.assertEqual(x.shape[1:], (3, 224, 224),
                             "every task must be standardised to 224x224 RGB")
            if i > 12:
                break
        self.assertEqual(seen, {"emotion", "fatigue", "pain"})

    def test_labels_stay_within_each_head(self):
        from medisight.dataset_loader import get_multitask_dataloaders
        train, _, _, meta = get_multitask_dataloaders(
            self.root, batch_size=4, num_workers=0, pin_memory=False)
        limits = {"emotion": 7, "fatigue": 2, "pain": 3}
        for i, (task, x, y) in enumerate(train):
            self.assertTrue(int(y.max()) < limits[task],
                            f"{task} label {int(y.max())} exceeds head size")
            if i > 12:
                break

    def test_trains_one_step_end_to_end(self):
        from medisight.dataset_loader import get_multitask_dataloaders
        from medisight.models import MultiTaskNet
        train, _, _, _ = get_multitask_dataloaders(
            self.root, batch_size=2, num_workers=0, pin_memory=False)
        m = MultiTaskNet(pretrained=False)
        opt = torch.optim.Adam(m.parameters(), lr=1e-4)
        crit = torch.nn.CrossEntropyLoss()
        for i, (task, x, y) in enumerate(train):
            opt.zero_grad()
            loss = crit(m(x, task=task), y)
            loss.backward()
            opt.step()
            self.assertTrue(torch.isfinite(loss), f"non-finite loss on {task}")
            if i >= 2:
                break


# =============================================================
# 6. Metrics and calibration
# =============================================================

class TestMetrics(unittest.TestCase):

    def test_confusion_matrix_and_per_class(self):
        from medisight.evaluate import confusion_matrix, per_class_metrics
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])
        cm = confusion_matrix(y_true, y_pred, 3)
        self.assertEqual(cm.sum(), 6)
        self.assertEqual(cm[0, 0], 1)
        m = per_class_metrics(cm, ["a", "b", "c"])
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertAlmostEqual(m["per_class"]["b"]["recall"], 1.0)

    def test_macro_f1_penalises_ignored_class(self):
        """
        The reason per-class metrics exist: a model that never predicts the rare class
        keeps a high accuracy but must lose macro-F1.
        """
        from medisight.evaluate import confusion_matrix, per_class_metrics
        y_true = np.array([0] * 95 + [1] * 5)
        y_pred = np.array([0] * 100)                 # never predicts class 1
        m = per_class_metrics(confusion_matrix(y_true, y_pred, 2), ["common", "rare"])
        self.assertAlmostEqual(m["accuracy"], 0.95)
        self.assertEqual(m["per_class"]["rare"]["recall"], 0.0)
        self.assertLess(m["macro"]["f1"], 0.55)


class TestCalibration(unittest.TestCase):

    def _overconfident(self, n=3000, c=5, correct_rate=0.7, boost=8.0, seed=0):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, c, n)
        z = rng.normal(0, 1, (n, c))
        hit = rng.random(n) < correct_rate
        for i in range(n):
            z[i, y[i] if hit[i] else (y[i] + 1) % c] += boost
        return torch.tensor(z, dtype=torch.float32), torch.tensor(y)

    def test_ece_of_perfect_calibration_is_low(self):
        from scripts.calibrate import expected_calibration_error
        probs = np.tile([[0.5, 0.5]], (1000, 1))
        labels = np.array([0, 1] * 500)
        ece, _ = expected_calibration_error(probs, labels)
        self.assertLess(ece, 0.02)

    def test_ece_detects_overconfidence(self):
        from scripts.calibrate import expected_calibration_error
        probs = np.tile([[0.99, 0.01]], (1000, 1))
        labels = np.array([0] * 600 + [1] * 400)     # 60% right, claims 99%
        ece, _ = expected_calibration_error(probs, labels)
        self.assertGreater(ece, 0.3)

    def test_temperature_scaling_reduces_ece(self):
        import torch.nn.functional as F
        from scripts.calibrate import (apply_temperature, expected_calibration_error,
                               fit_temperature)
        z, y = self._overconfident()
        half = len(y) // 2
        T = fit_temperature(z[:half], y[:half])          # fit on "val"
        before, _ = expected_calibration_error(
            F.softmax(z[half:], 1).numpy(), y[half:].numpy())
        after, _ = expected_calibration_error(
            F.softmax(apply_temperature(z[half:], T), 1).numpy(), y[half:].numpy())
        self.assertGreater(T, 1.0, "an overconfident model needs T > 1")
        self.assertLess(after, before, "temperature scaling must reduce ECE")

    def test_temperature_scaling_preserves_argmax(self):
        """
        The claim that calibration is free. Dividing by a positive scalar is monotonic,
        so no prediction may change -- and therefore accuracy cannot change.
        """
        from scripts.calibrate import apply_temperature
        z, y = self._overconfident()
        for T in (0.5, 1.5, 2.7, 10.0):
            self.assertTrue(torch.equal(z.argmax(1), apply_temperature(z, T).argmax(1)),
                            f"argmax changed at T={T}")

    def test_temperature_is_positive(self):
        from scripts.calibrate import fit_temperature
        z, y = self._overconfident()
        self.assertGreater(fit_temperature(z, y), 0.0)


# =============================================================
# 7. Crop sensitivity
# =============================================================

class TestCropSensitivity(unittest.TestCase):

    def test_zero_padding_is_identity(self):
        from experiments.crop_sensitivity import rescale_crop
        x = torch.randn(3, 48, 48)
        self.assertTrue(torch.equal(rescale_crop(x, 0.0), x))

    def test_output_shape_preserved(self):
        from experiments.crop_sensitivity import rescale_crop
        x = torch.randn(1, 48, 48)
        for p in (-0.2, -0.1, 0.1, 0.3):
            self.assertEqual(rescale_crop(x, p).shape, x.shape,
                             f"padding {p} changed the tensor shape")

    def test_zoom_in_magnifies_centre(self):
        from experiments.crop_sensitivity import rescale_crop
        x = torch.zeros(1, 48, 48)
        x[0, 22:26, 22:26] = 1.0                    # small central square
        zoomed = rescale_crop(x, -0.25)
        self.assertGreater(zoomed.sum(), x.sum(),
                           "cropping in then resizing back should enlarge the centre")

    def test_extreme_crop_raises(self):
        from experiments.crop_sensitivity import rescale_crop
        with self.assertRaises(ValueError):
            rescale_crop(torch.randn(1, 48, 48), -0.5)


# =============================================================
# 8. Baselines
# =============================================================

class TestBaselines(FixtureCase):

    def test_numpy_hog_shape_and_determinism(self):
        from medisight.baselines import hog_numpy
        img = np.random.default_rng(0).integers(0, 255, (64, 64)).astype(np.float64)
        f1 = hog_numpy(img)
        f2 = hog_numpy(img)
        self.assertGreater(len(f1), 100)
        self.assertTrue(np.allclose(f1, f2))
        self.assertTrue(np.isfinite(f1).all())

    def test_numpy_hog_responds_to_orientation(self):
        """Horizontal and vertical edges must not produce the same descriptor."""
        from medisight.baselines import hog_numpy
        horiz = np.zeros((64, 64)); horiz[32:, :] = 255
        vert = np.zeros((64, 64)); vert[:, 32:] = 255
        self.assertFalse(np.allclose(hog_numpy(horiz), hog_numpy(vert)))

    def test_hog_blocks_are_normalised(self):
        from medisight.baselines import hog_numpy
        img = np.random.default_rng(1).integers(0, 255, (64, 64)).astype(np.float64)
        f = hog_numpy(img)
        self.assertTrue((f >= 0).all())
        self.assertLessEqual(f.max(), 1.0 + 1e-9)

    def test_majority_baseline_predicts_one_class(self):
        from medisight.baselines import baseline_majority
        from medisight.dataset_loader import build_datasets
        tr, _, te, classes, _ = build_datasets("pain", self.root, augment=False)
        y_true, y_pred, info = baseline_majority(tr, te, classes)
        self.assertEqual(len(set(y_pred.tolist())), 1)
        self.assertEqual(len(y_true), len(te))
        self.assertIn(info["majority_class"], classes)

    def test_brightness_is_equally_strong_across_tasks(self):
        """
        Brightness must be a multiply in PIXEL space, not a shift in normalised space.
        The old `x + (f-1)*2.0` dimmed emotion by 0.30 of the range and fatigue by 0.135,
        because their stds differ, so the robustness table compared perturbations 2.2x
        apart in strength under one label.
        """
        from medisight.evaluate import _brightness, _norm_stats

        for task in ("emotion", "fatigue"):
            mean, std = _norm_stats(task)
            pixels = torch.full((len(mean), 4, 4), 0.5)
            x = (pixels - mean) / std
            back = _brightness(0.7, mean, std)(x) * std + mean
            self.assertAlmostEqual(float(back.flatten()[0]), 0.35, places=5)

    def test_baseline_subsample_is_random_and_seed_stable(self):
        """
        Guards the sampling bug that made the EAR and HOG baselines score a different
        test set from the models. ImageFolder sorts by class and the split hands out
        whole subjects, so a contiguous head is one subject with a skewed class balance.
        """
        from medisight.baselines import subsample_indices

        class FakeDS:
            def __len__(self):
                return 1000

        ds = FakeDS()
        idx = subsample_indices(ds, 100)
        self.assertEqual(len(idx), 100)
        self.assertNotEqual(idx, list(range(100)))
        self.assertEqual(len(set(idx)), 100)
        self.assertEqual(idx, subsample_indices(ds, 100))       # seeded, reproducible

        # A head slice of a class-sorted set is single-class; a random one is not.
        labels = [0] * 500 + [1] * 500
        drawn = [labels[i] for i in idx]
        self.assertGreater(min(drawn.count(0), drawn.count(1)), 30)

        # No cap, or a cap above the split size, must score everything.
        self.assertEqual(subsample_indices(ds, None), list(range(1000)))
        self.assertEqual(subsample_indices(ds, 5000), list(range(1000)))

    def test_ear_predictions_score_undetected_faces_as_majority(self):
        """
        Frames MediaPipe found no face in must still be scored, and must not be scored
        as Drowsy -- dropping them or defaulting them to the positive class both flatter
        the baseline. Class order is read from `classes`, not assumed.
        """
        from medisight.baselines import ear_predictions
        classes = ["Drowsy", "Non Drowsy"]
        pred = ear_predictions([0.10, 0.30, None], classes, threshold=0.21)
        self.assertEqual(pred.tolist(), [0, 1, 1])

        flipped = ["Non Drowsy", "Drowsy"]
        pred = ear_predictions([0.10, 0.30, None], flipped, threshold=0.21)
        self.assertEqual(pred.tolist(), [1, 0, 0])

    def test_saving_one_baseline_keeps_the_others(self):
        """
        `--baseline ear` after a full run used to rewrite the file with that single key
        and silently drop majority / hog_svm / resnet18 from the report tables.
        """
        import json
        from medisight import baselines as B

        tmp = tempfile.mkdtemp()
        old_dir = B.RESULTS_DIR
        B.RESULTS_DIR = tmp
        try:
            args = argparse.Namespace(model="fatigue", tag=None)
            B._save(args, ["Drowsy", "Non Drowsy"], True, {"majority": {"accuracy": 0.5}})
            path = B._save(args, ["Drowsy", "Non Drowsy"], True, {"ear": {"accuracy": 0.6}})
            with open(path) as f:
                saved = json.load(f)
            self.assertEqual(sorted(saved["baselines"]), ["ear", "majority"])
        finally:
            B.RESULTS_DIR = old_dir
            shutil.rmtree(tmp, ignore_errors=True)


# =============================================================
# 9. Inference wiring (no MediaPipe required)
# =============================================================

class TestInferenceWiring(unittest.TestCase):

    def test_bgr_to_rgb_conversion_is_present(self):
        """
        Guards the deployment bug: OpenCV gives BGR, ToPILImage assumes RGB, and
        training used RGB. Without an explicit conversion every prediction is made on
        channel-swapped input.
        """
        src = source("medisight/medisight_ai.py")
        self.assertIn("cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)", src,
                      "the BGR->RGB conversion has gone missing from process_frame")
        head = src.split("def _predict_emotion")[0]
        self.assertNotIn("self._predict_emotion(face_roi)", head,
                         "predictions must be fed the converted RGB crop, not the BGR one")

    def test_landmark_docstring_says_478(self):
        src = source("medisight/face_detector.py")
        self.assertIn("478", src)
        self.assertNotIn("Extract 468 facial landmarks", src)

    def test_perclos_is_wired_into_pipeline(self):
        src = source("medisight/medisight_ai.py")
        for token in ("PerclosTracker", "eye_aspect_ratio", "enable_perclos",
                      "recalibrate_perclos"):
            self.assertIn(token, src, f"{token} missing from medisight/medisight_ai.py")

    def test_demo_exposes_recalibrate_hotkey(self):
        src = source("scripts/demo.py")
        self.assertIn("recalibrate_perclos", src)
        self.assertIn("ord('c')", src)


class TestRobustnessSubset(unittest.TestCase):
    """
    The robustness sweep caps the test set to keep 7 passes affordable. ImageFolder
    sorts samples by class, so a contiguous head is nearly single-class and every
    delta gets measured against a skewed clean accuracy -- which is how a blur pass
    ended up 'improving' fatigue accuracy by +0.34.
    """

    def _labels(self):
        # A class-sorted binary set with the real DDD test proportions.
        return torch.cat([torch.zeros(3558), torch.ones(2971)])

    def test_contiguous_head_is_single_class(self):
        self.assertEqual(float(self._labels()[:2000].mean()), 0.0)

    def test_seeded_random_subset_tracks_full_distribution(self):
        labels = self._labels()
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(labels), generator=g)[:2000]
        self.assertAlmostEqual(float(labels[idx].mean()), float(labels.mean()),
                               delta=0.05)

    def test_sweep_does_not_slice_a_contiguous_range(self):
        src = source("medisight/evaluate.py")
        self.assertNotIn("Subset(dataset, range(limit))", src,
                         "robustness_sweep is back to a class-sorted contiguous head")
        self.assertIn("randperm", src)


class TestSweepResume(unittest.TestCase):
    """
    A --dry_run rehearsal runs every sweep step under the same name with
    --epochs 1. Resume keyed on the step name alone therefore reported the real
    sweep as already finished, and analysis steps -- whose command is identical
    either way -- would have been scored against rehearsal checkpoints.
    """

    def setUp(self):
        from scripts import run_sweep
        self.rs = run_sweep
        self.tmp = tempfile.mkdtemp()
        # run() calls save_state(), which writes to the real results dir.
        self._saved = run_sweep.STATE_PATH
        run_sweep.STATE_PATH = os.path.join(self.tmp, "state.json")
        self.now = time.strftime("%Y-%m-%d %H:%M:%S")

    def tearDown(self):
        self.rs.STATE_PATH = self._saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_identical_command_is_skipped(self):
        state = {"done": {"s": {"when": self.now, "cmd": ["-c", "pass"]}}}
        self.assertTrue(self.rs.run("s", ["-c", "pass"], state, allow_fail=True))
        self.assertEqual(state["done"]["s"]["when"], self.now)

    def test_changed_command_reruns(self):
        state = {"done": {"s": {"when": self.now, "cmd": ["-c", "pass"]}}}
        self.rs.run("s", ["-c", "print(0)"], state, allow_fail=True)
        self.assertEqual(state["done"]["s"]["cmd"], ["-c", "print(0)"])

    def test_newer_dependency_reruns(self):
        dep = os.path.join(self.tmp, "ckpt.pth")
        open(dep, "w").close()
        state = {"done": {"s": {"when": "2000-01-01 00:00:00",
                                "cmd": ["-c", "pass"]}}}
        self.rs.run("s", ["-c", "pass"], state, allow_fail=True, depends_on=dep)
        self.assertNotEqual(state["done"]["s"]["when"], "2000-01-01 00:00:00")


# =============================================================

def main():
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    verbosity = 2 if "-v" in sys.argv else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)

    print()
    if result.wasSuccessful():
        print(f"All {result.testsRun} tests passed.")
        print("\nNote: these cover logic that needs no dataset. Accuracy numbers still")
        print("require Stage 0 and Stage 3 on a machine with the data -- see docs/UPGRADE.md.")
    else:
        print(f"{len(result.failures)} failures, {len(result.errors)} errors "
              f"out of {result.testsRun} tests.")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
