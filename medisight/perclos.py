"""
Eye Aspect Ratio (EAR) and PERCLOS — classical, training-free drowsiness detection.

Why this file exists
--------------------
Fatigue is a temporal phenomenon. A single frame of a person mid-blink is
indistinguishable from a single frame of a person falling asleep; what separates them
is *how long* the eyes stay shut. The existing DrowsinessNet classifies isolated
frames, which means it cannot represent the thing it is trying to detect. Meanwhile
the 478-point face mesh — the standard signal for exactly this task — was being
computed every frame and thrown away.

PERCLOS (PERcentage of eye CLOSure) is the measure the transportation-safety
literature actually uses: the fraction of a time window during which the eyes are
closed. It needs no training data at all.

References
----------
Soukupová & Čech (2016), "Real-Time Eye Blink Detection using Facial Landmarks":
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
Wierwille et al. (1994), the original PERCLOS drowsiness work.

The denormalization trap
------------------------
`FaceDetector.get_landmarks` returns coordinates normalized to [0,1] as (x/w, y/h).
EAR is a ratio of *vertical* to *horizontal* distances. On a 1280x720 frame, normalized
space is stretched 16:9 relative to pixel space, so taking the ratio in normalized
coordinates scales EAR by roughly h/w — and, worse, the error changes with camera
resolution, so a threshold tuned at 640x480 is silently wrong at 1280x720.

Every function here denormalizes by (w, h) before measuring anything.
`tests/test_medisight.py` asserts that the same face at two resolutions produces the same
EAR, so this guard cannot be removed without a test failing.
"""

import time
from collections import deque

import numpy as np

# MediaPipe FaceMesh indices, in Soukupová & Čech p1..p6 order.
# p1/p4 are the horizontal corners; p2,p3 (upper) pair with p6,p5 (lower).
# All six per eye are contained in FACEMESH_LEFT_EYE / FACEMESH_RIGHT_EYE.
LEFT_EYE_EAR_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_EAR_IDX = [33, 160, 158, 133, 153, 144]

# Literature default. On DDD it scores 0.5993 macro-F1, against 0.6094 for the best
# global alternative and 0.6294 for that split's uncheatable optimum -- so it is a
# reasonable fallback and not the best available. Used when calibration is disabled, and
# as the provisional value until calibration completes. See PerclosTracker.
DEFAULT_EAR_THRESHOLD = 0.21

# Per-person closure ratio: threshold = ratio x that person's own 75th-percentile EAR,
# where that percentile is taken over the OPEN-EYE calibration window this class collects.
# Measured, not chosen. Mean over the four DDD VALIDATION drivers of (own optimum / own
# open-eye p75); the four test drivers are held out of the fit and score 0.7604 macro-F1
# with it, against 0.6094 for the best global threshold. The 0.75 this replaced came from
# dividing a global threshold by a POOLED percentile, which is a different quantity, and
# scored 0.6013 -- no better than not calibrating. Fitting against an all-frame percentile
# instead gives 0.9455, which is the right idea measured against a denominator this class
# never sees; multiplied by an open-eye baseline it sets thresholds ~3 % high and gives
# back 0.0294 of the gain. See PerclosTracker and experiments/perclos_ratio.py.
DEFAULT_CLOSURE_RATIO = 0.9148


def _ear_from_points(pts):
    """
    EAR for one eye from six (x, y) points already in PIXEL space, p1..p6 order.
    """
    p1, p2, p3, p4, p5, p6 = (np.asarray(p, dtype=np.float64) for p in pts)
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-9:
        return 0.0
    return float(vertical / (2.0 * horizontal))


def eye_aspect_ratio(landmarks, w, h, indices=None):
    """
    Mean EAR over both eyes.

    Args:
        landmarks: (N, 2) or (N, 3) array of NORMALIZED coordinates, N >= 388.
                   Works with both the 468-point mesh and the 478-point refined mesh,
                   since every index used here is below 468.
        w, h:      frame width and height in pixels. Required -- see module docstring.
        indices:   optional list of 6 indices to measure a single eye instead.

    Returns:
        float EAR. Roughly 0.25-0.35 for an open eye, under ~0.15 for a closed one,
        though the absolute value varies enough between people that
        `PerclosTracker` calibrates rather than trusting these figures.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.ndim != 2 or lm.shape[0] < max(LEFT_EYE_EAR_IDX + RIGHT_EYE_EAR_IDX) + 1:
        raise ValueError(f"expected a landmark array of at least 388 rows, got {lm.shape}")

    # Denormalize. This is the whole ballgame -- see module docstring.
    scale = np.array([float(w), float(h)], dtype=np.float64)
    xy = lm[:, :2] * scale

    if indices is not None:
        return _ear_from_points([xy[i] for i in indices])

    left = _ear_from_points([xy[i] for i in LEFT_EYE_EAR_IDX])
    right = _ear_from_points([xy[i] for i in RIGHT_EYE_EAR_IDX])
    return (left + right) / 2.0


class PerclosTracker:
    """
    Rolling PERCLOS over a time window, with per-person threshold calibration.

    Why calibrate instead of hardcoding 0.21
    ----------------------------------------
    Baseline EAR varies substantially with eye shape, glasses, and camera angle. Some
    people sit at 0.35 wide awake; others at 0.22. A fixed 0.21 threshold means one of
    those two is either never detected or permanently flagged. So: measure the person's
    own open-eye baseline over the first `calibration_frames` frames, and set

        threshold = closure_ratio * baseline

    The baseline uses the 75th percentile rather than the mean, so a blink or two
    during calibration does not drag it down.

    What the measurement said about closure_ratio
    ---------------------------------------------
    The default was 0.75 for most of this project's life, and 0.75 was wrong here.

    It came from a POOLED fit: `experiments/ear_threshold.py` divides the best global
    threshold by the 75th percentile of the whole validation pool, giving 0.2083 / 0.2860
    = 0.7285, which looked like confirmation. It is not, and the quotient is not even
    stable -- the same division on the test split gives 0.8502.

    The two quantities come apart on the numerator, and the four validation drivers show
    where. Their own 75th percentiles average 0.2739 against the pool's 0.2860, so the
    denominator transfers within 4 %. Their own best thresholds average 0.2592 against the
    single best shared threshold's 0.2083, a 20 % gap: one threshold serving four people
    has to trade a wide-eyed driver's recall against a narrow-eyed driver's precision, and
    the compromise lands well below what any of them would pick alone. Dividing that
    compromise by a percentile produces a number that describes neither.

    `experiments/perclos_ratio.py` measures the per-person quantity directly: for each
    held-out driver, that driver's own best threshold divided by that driver's own 75th
    percentile -- taken over OPEN-EYE frames, because that is what the calibration window
    below collects. Across all eight val+test drivers it lands at 0.902 (sd 0.050, range
    0.794-0.950) -- tight enough to be worth calling a constant, and nowhere near 0.75.

    Scored on the four test drivers, pooled over 6529 frames (macro-F1):

        0.5993   global, literature 0.21
        0.6013   per-person 0.75 x own open-eye p75   <- what this class used to ship
        0.6094   global, 0.75 x p75 of the validation POOL
        0.7310   per-person 0.9455 x own open-eye p75 <- ratio fitted on all frames
        0.7604   per-person 0.9148 x own open-eye p75 <- fitted on the val drivers only
        0.7801   per-person oracle, each driver's own optimum (upper bound)

    So the shipped calibration bought nothing -- 0.6013 against 0.6094 for not calibrating
    at all -- while the design was never the problem: with the right ratio, per-person
    calibration gains 0.1510 macro-F1 over the best global threshold and closes 88 % of
    the gap to the oracle. Round numbers are what got this wrong the first time.

    The two per-person 0.9x rows differ only in which percentile the ratio was fitted
    against. 0.9455 comes from dividing by all of a driver's frames, closed eyes included,
    which drags the denominator down and the ratio up; multiplied by the open-eye baseline
    this class actually measures, it sets every threshold about 3 % high, over-flags Drowsy
    and gives back 0.0294 of the gain. The default is 0.9148, fitted against the same
    open-eye percentile the tracker estimates, over the four VALIDATION drivers only.

    One caveat on the constant itself: driver C's own curve is bimodal and weakly
    identified -- it peaks at macro-F1 0.5263, and its accuracy argmax sits at 0.3100
    (ratio 0.802) against its macro-F1 argmax of 0.3710 (ratio 0.9502). C's contribution
    to the mean therefore depends on which objective is maximised, so the sd 0.0288 across
    four drivers is a lower bound on the uncertainty here, not the whole of it.

    Three earlier versions of this comment were wrong -- first that the formula loses to a
    fixed threshold (measured with `baseline_ear` self-calibrating on the split it scored),
    then that 0.75 was confirmed (the pooled/per-person mix-up above), then 0.9455 (the
    right idea against a denominator this class never sees). The first two traced to an EAR
    baseline that sampled `range(3000)` of a class-and-subject-sorted split and so measured
    one driver; see `baselines.subsample_indices`.

    What is still unmeasured
    ------------------------
    This class estimates the percentile from `calibration_frames` (60) frames, not the
    ~200-2000 open-eye frames per driver that measurement had. Resampling 60 random
    open-eye frames per driver costs almost nothing -- 0.7605 +/- 0.0039, worst of 400
    draws 0.7488, still far above every global row. But a real window is 60 CONSECUTIVE and
    consecutive frames are correlated: a window that opens mid-yawn stays unlucky for its
    whole length, which random resampling cannot reproduce. That residual needs a temporal
    recording per individual, which no split in this project provides. Press C to
    recalibrate when a session starts badly.

    Note on the window: PERCLOS is only meaningful over ordered frames with real
    timestamps. It is a live-video measure, not something that can be computed over a
    shuffled test set -- which is why docs/UPGRADE.md compares single-frame EAR against
    DrowsinessNet and evaluates PERCLOS separately on recorded clips.
    """

    def __init__(self,
                 window_seconds=30.0,
                 closure_ratio=DEFAULT_CLOSURE_RATIO,
                 calibration_frames=60,
                 fixed_threshold=None,
                 drowsy_perclos=0.15,
                 blink_min_frames=1):
        self.window_seconds = float(window_seconds)
        self.closure_ratio = float(closure_ratio)
        self.calibration_frames = int(calibration_frames)
        self.drowsy_perclos = float(drowsy_perclos)
        self.blink_min_frames = int(blink_min_frames)

        # When set, calibration is skipped entirely and this value is used as-is.
        self.fixed_threshold = fixed_threshold

        self._samples = deque()        # (timestamp, ear, is_closed)
        self._calib = []
        self.baseline_ear = None
        self.blink_count = 0
        self._closed_run = 0

    # -- calibration ------------------------------------------------------

    @property
    def is_calibrated(self):
        return self.fixed_threshold is not None or self.baseline_ear is not None

    @property
    def threshold(self):
        if self.fixed_threshold is not None:
            return float(self.fixed_threshold)
        if self.baseline_ear is None:
            return DEFAULT_EAR_THRESHOLD      # provisional, until calibration completes
        return self.closure_ratio * self.baseline_ear

    def recalibrate(self):
        """Discard the learned baseline and start calibration again (demo hotkey 'c')."""
        self._calib = []
        self.baseline_ear = None

    def _maybe_calibrate(self, ear):
        if self.fixed_threshold is not None or self.baseline_ear is not None:
            return
        self._calib.append(ear)
        if len(self._calib) >= self.calibration_frames:
            # 75th percentile: robust to blinks landing inside the calibration window.
            self.baseline_ear = float(np.percentile(self._calib, 75))

    # -- main loop --------------------------------------------------------

    def update(self, ear, timestamp=None):
        """
        Feed one frame's EAR. Returns a dict describing the current state.
        """
        if timestamp is None:
            timestamp = time.time()

        self._maybe_calibrate(ear)

        thr = self.threshold
        closed = ear < thr

        # Blink = a run of closed frames that has just ended.
        if closed:
            self._closed_run += 1
        else:
            if self._closed_run >= self.blink_min_frames:
                self.blink_count += 1
            self._closed_run = 0

        self._samples.append((timestamp, ear, closed))
        self._evict(timestamp)

        return self.state(timestamp)

    def _evict(self, now):
        cutoff = now - self.window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

    @property
    def perclos(self):
        """
        Fraction of the current window with eyes closed, in [0, 1].

        Frame-count based, which is exact for a constant frame rate and a good
        approximation otherwise. Returns 0.0 on an empty window.
        """
        if not self._samples:
            return 0.0
        closed = sum(1 for _, _, c in self._samples if c)
        return closed / len(self._samples)

    def state(self, now=None):
        p = self.perclos
        return {
            "ear": self._samples[-1][1] if self._samples else None,
            "threshold": self.threshold,
            "baseline_ear": self.baseline_ear,
            "calibrated": self.is_calibrated,
            "calibration_progress": (1.0 if self.is_calibrated
                                     else len(self._calib) / max(self.calibration_frames, 1)),
            "perclos": p,
            "window_samples": len(self._samples),
            "blink_count": self.blink_count,
            "eyes_closed": self._samples[-1][2] if self._samples else False,
            "drowsy": p >= self.drowsy_perclos and self.is_calibrated,
        }

    def reset(self):
        self._samples.clear()
        self.blink_count = 0
        self._closed_run = 0


def classify_frame(ear, threshold=DEFAULT_EAR_THRESHOLD):
    """
    Single-frame drowsiness call from EAR alone.

    This is the comparison that matters against DrowsinessNet: unordered test frames
    admit no temporal measure, so PERCLOS cannot be scored on them, but a plain
    threshold on EAR can. See medisight/baselines.py.

    Returns "Drowsy" / "Non Drowsy" to match the DDD class names.
    """
    return "Drowsy" if ear < threshold else "Non Drowsy"


if __name__ == "__main__":
    # Synthetic sanity check -- no camera, no model, no data.
    def synth_eye(openness, cx=0.5, cy=0.5, half_w=0.06, w=640, h=480):
        """Build a 478-row normalized landmark array with a controllable eye opening."""
        lm = np.zeros((478, 3))
        # Vertical half-height in PIXELS, converted back to normalized space.
        half_h_px = openness * (half_w * w)
        for idx in (LEFT_EYE_EAR_IDX, RIGHT_EYE_EAR_IDX):
            p1, p2, p3, p4, p5, p6 = idx
            lm[p1] = [cx - half_w, cy, 0]
            lm[p4] = [cx + half_w, cy, 0]
            for up, dn, dx in ((p2, p6, -half_w / 3), (p3, p5, half_w / 3)):
                lm[up] = [cx + dx, cy - half_h_px / h, 0]
                lm[dn] = [cx + dx, cy + half_h_px / h, 0]
        return lm

    print("EAR open  :", round(eye_aspect_ratio(synth_eye(0.35), 640, 480), 4))
    print("EAR closed:", round(eye_aspect_ratio(synth_eye(0.02), 640, 480), 4))

    t = PerclosTracker(window_seconds=10, calibration_frames=30)
    ts = 0.0
    for i in range(30):                      # calibration, eyes open
        t.update(eye_aspect_ratio(synth_eye(0.35), 640, 480), ts); ts += 1 / 30
    print("calibrated:", t.is_calibrated, "baseline:", round(t.baseline_ear, 4),
          "threshold:", round(t.threshold, 4))
    for i in range(60):                      # then eyes shut
        t.update(eye_aspect_ratio(synth_eye(0.02), 640, 480), ts); ts += 1 / 30
    s = t.state()
    print(f"PERCLOS after 2s closed: {s['perclos']:.2f}  drowsy={s['drowsy']}")
