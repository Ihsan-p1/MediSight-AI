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
`test_medisight.py` asserts that the same face at two resolutions produces the same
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

# Literature default. Only used when calibration is explicitly disabled -- see
# PerclosTracker for why a fixed threshold is a bad default.
DEFAULT_EAR_THRESHOLD = 0.21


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

    The fixed-threshold variant is still evaluated in the report (UPGRADE.md 4.3) so
    this choice is defended with a number rather than an assertion.

    Note on the window: PERCLOS is only meaningful over ordered frames with real
    timestamps. It is a live-video measure, not something that can be computed over a
    shuffled test set -- which is why UPGRADE.md compares single-frame EAR against
    DrowsinessNet and evaluates PERCLOS separately on recorded clips.
    """

    def __init__(self,
                 window_seconds=30.0,
                 closure_ratio=0.75,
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
    threshold on EAR can. See baselines.py.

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
