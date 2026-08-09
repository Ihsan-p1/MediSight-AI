"""
Measure `closure_ratio` as the per-person constant it actually is.

The confusion this exists to resolve
------------------------------------
`experiments/ear_threshold.py` fits a single GLOBAL threshold and divides it by the
75th percentile of the whole validation pool, calling the quotient the "implied
closure_ratio". That quotient is a property of a pooled distribution over many drivers.

`PerclosTracker` uses `closure_ratio` for something different: it takes the 75th
percentile of ONE person's own EARs, over a short calibration window, and multiplies.
Those two ratios are not the same number, and there is no reason they should be. On the
four validation drivers the denominators do agree -- their own 75th percentiles average
0.2739 against the pool's 0.2860 -- but the numerators do not: their own best thresholds
average 0.2592 against 0.2083 for the single best shared one, because one threshold
serving four people trades a wide-eyed driver's recall against a narrow-eyed driver's
precision and settles below what any of them would choose. The pooled quotient inherits
that compromise. It is not stable either: 0.7285 on validation, 0.8502 on test.

So the pooled fit cannot validate the per-person constant. This script measures that
constant directly, and the answer is 0.9148, not the 0.75 the tracker used to default to.

Which percentile, over which frames
-----------------------------------
The denominator has to be the one the tracker will actually divide by, and the tracker
calibrates on frames the user was told to keep their eyes open for -- `scripts/demo.py` prints
"C - Recalibrate EAR baseline (keep eyes open, then press)". So the runtime baseline is
the 75th percentile of that person's OPEN-eye EARs, which is systematically above the
75th percentile of all their frames, because the closed ones sit at the bottom.

The gap is small but it is not zero, and it is not the same for everybody: K's open-eye
percentile is 6.4 % above their all-frame one, ZB's 1.8 %. A ratio fitted against
all-frame percentiles and then multiplied by an open-eye one sets every threshold too
high and over-flags Drowsy -- measured, that costs 0.0294 macro-F1, a sixth of the gain
per-person calibration is after. Both denominators are therefore recorded per subject;
`own_ratio` is the runtime one and is what gets fitted and shipped.

Method
------
For each subject in a split, using that subject's frames alone:

    p75_open  = 75th percentile of that subject's OPEN-eye EARs   <- runtime denominator
    p75_all   = 75th percentile of all that subject's EARs
    own_opt   = the threshold maximising that subject's macro-F1
    own_ratio = own_opt / p75_open

`own_ratio` is the quantity `closure_ratio` is supposed to be. Its mean is fitted on
the VALIDATION subjects and applied to the TEST subjects, so no test label informs the
constant -- the same discipline the global fit follows. `own_ratio_all_frames` is kept
alongside it only because the pooled quotient in `ear_threshold.py` has an all-frame
denominator, and the two can only be compared on the same footing.

Six thresholding schemes are then scored on the test split, pooled into one confusion
matrix so the numbers are comparable with every other EAR row in this project:

    global        0.75 x p75(validation pool)      -- what a non-calibrating run uses
    global        0.21                             -- the literature constant
    per-person    0.75 x p75_open(that person)     -- PerclosTracker's former default
    per-person    ratio_fitted x p75_open          -- the corrected constant
    per-person    ratio_all_frames x p75_open      -- the units mismatch, priced
    per-person    that person's own optimum        -- oracle, fitted on own labels

The oracle is an upper bound, not a result: it sees the labels it is scored on. It is
reported to show how much of the achievable gain the fitted ratio actually captures.

What this still does not measure
--------------------------------
PerclosTracker estimates the percentile from `calibration_frames` (60) frames, not from
the ~200-2000 open-eye frames this script has per subject. The final section resamples
60-frame windows to put a spread on that, but a real deployment also has temporal
structure this frame split does not: the demo's first 60 frames arrive in order, so an
unlucky window stays unlucky for its whole length. That part still needs a recorded
per-individual clip.

One subject is also weakly identified. Driver C's own curve peaks at macro-F1 0.5263 and
is bimodal: the macro-F1 argmax is 0.3710 but the accuracy argmax is 0.3100, a ratio of
0.802 instead of 0.9502. So C's contribution to the fitted mean depends on which
objective is being maximised, and `fitted_ratio_sd` -- computed over four subjects at one
fixed objective -- understates the real uncertainty in the constant.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.baselines import collect_ears, ear_predictions              # noqa: E402
from medisight.dataset_loader import build_datasets, subject_of            # noqa: E402
from medisight.evaluate import confusion_matrix, per_class_metrics         # noqa: E402
from experiments.seed_variance import wilson                     # noqa: E402
from medisight.perclos import DEFAULT_CLOSURE_RATIO, DEFAULT_EAR_THRESHOLD  # noqa: E402

from medisight.paths import RESULTS_DIR  # noqa: E402
RAW_CACHE = os.path.join(RESULTS_DIR, "ear_threshold_raw.json")
# The value `PerclosTracker` used before this script was written. Kept as a named
# constant so the "what it used to do" rows stay reproducible after the default moved.
FORMER_RATIO = 0.75

# The class whose frames the runtime calibration window is meant to contain. `scripts/demo.py`
# tells the user to keep their eyes open and press C, so the baseline percentile is an
# open-eye percentile, and the ratio has to be measured against one.
OPEN_EYE_CLASS = "Non Drowsy"

# 1 mF grid over the range EAR plausibly takes on a 0-1 scale. Fixed rather than derived
# from the split so the per-subject optima below are comparable across splits.
GRID = np.round(np.arange(0.10, 0.4501, 0.001), 4)


def split_paths(dataset):
    """Image paths in split order, unwrapping SubsetWrapper/Subset down to ImageFolder."""
    base, idx = dataset, None
    while hasattr(base, "base") or hasattr(base, "dataset"):
        inner = getattr(base, "base", None) or getattr(base, "dataset", None)
        idx = list(base.indices) if idx is None else [base.indices[i] for i in idx]
        base = inner
    paths = [s[0] for s in base.samples]
    return [paths[i] for i in idx] if idx is not None else paths


def pooled_scores(groups, classes):
    """
    Macro-F1 and accuracy over one confusion matrix built from several (ears, labels,
    threshold) groups. Pooling rather than averaging per-subject scores keeps these
    numbers on the same footing as every other EAR row in the project, which is computed
    over the whole split at once.
    """
    y_true, y_pred = [], []
    for ears, labels, threshold in groups:
        y_pred.extend(ear_predictions(ears, classes, threshold))
        y_true.extend(labels)
    m = per_class_metrics(
        confusion_matrix(np.array(y_true), np.array(y_pred), len(classes)), classes)
    return m["macro"]["f1"], m["accuracy"]


def subject_groups(dataset, ears, labels):
    """{subject_id: (ears, labels)} for one split."""
    subjects = [subject_of(p) for p in split_paths(dataset)]
    if len(subjects) != len(ears):
        raise RuntimeError(f"{len(subjects)} paths but {len(ears)} EARs -- the EAR pass "
                           "was run over a subset. Re-run it over the full split.")
    out = {}
    for s in sorted(set(subjects)):
        idx = [i for i, x in enumerate(subjects) if x == s]
        out[s] = ([ears[i] for i in idx], [labels[i] for i in idx])
    return out


def p75(ears):
    return float(np.percentile([e for e in ears if e is not None], 75))


def p75_open(ears, labels, classes):
    """
    75th percentile over OPEN-eye frames only -- the quantity PerclosTracker estimates.

    Raises if the split has no open-eye class rather than silently falling back to `p75`,
    since the difference between the two is exactly what this script exists to keep
    straight.
    """
    if OPEN_EYE_CLASS not in classes:
        raise RuntimeError(f"no {OPEN_EYE_CLASS!r} class in {classes} -- the runtime "
                           "denominator is an open-eye percentile and cannot be measured "
                           "without knowing which frames those are")
    k = classes.index(OPEN_EYE_CLASS)
    v = [e for e, y in zip(ears, labels) if e is not None and y == k]
    if not v:
        raise RuntimeError("no open-eye frames for a subject")
    return float(np.percentile(v, 75))


def own_optimum(ears, labels, classes):
    """The threshold maximising this subject's own macro-F1, and that score."""
    best_t, best_f1 = None, -1.0
    for t in GRID:
        f1, _ = pooled_scores([(ears, labels, float(t))], classes)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def profile(groups, classes):
    """Per-subject percentiles, optimum and ratios."""
    rows = {}
    for s, (ears, labels) in groups.items():
        if len(set(labels)) < 2:
            continue                      # a single-class subject has no informative optimum
        q_all = p75(ears)
        q_open = p75_open(ears, labels, classes)
        opt, f1 = own_optimum(ears, labels, classes)
        rows[s] = {"n": len(labels), "p75_open": q_open, "p75_all": q_all,
                   "own_optimum": opt, "own_macro_f1": f1,
                   # The shipped constant. Denominator matches what the tracker measures.
                   "own_ratio": opt / q_open,
                   # Only for comparison against ear_threshold.py's pooled quotient,
                   # whose denominator is over all frames.
                   "own_ratio_all_frames": opt / q_all}
    return rows


def window_spread(groups, classes, ratio, frames, draws, seed=0):
    """
    Spread of the pooled score when each person's percentile comes from `frames`
    open-eye frames instead of all of them -- the situation PerclosTracker is actually in.

    Drawn from the open-eye frames only, to match both the fitted ratio's denominator and
    the instruction the demo gives ("keep eyes open, then press C"). The frames are drawn
    at random because this split has no temporal order. A real calibration window is 60
    CONSECUTIVE frames, which is a worse estimator than a random 60: consecutive frames
    are correlated, so an unlucky window stays unlucky for its whole length. Read this
    spread as a floor on the real one.
    """
    rng = np.random.default_rng(seed)
    k = classes.index(OPEN_EYE_CLASS)
    pools = {s: [e for e, y in zip(ears, labels) if e is not None and y == k]
             for s, (ears, labels) in groups.items()}
    scores = []
    for _ in range(draws):
        batch = []
        for s, (ears, labels) in groups.items():
            pool = pools[s]
            take = rng.choice(len(pool), size=min(frames, len(pool)), replace=False)
            thr = ratio * float(np.percentile([pool[i] for i in take], 75))
            batch.append((ears, labels, thr))
        scores.append(pooled_scores(batch, classes)[0])
    a = np.array(scores)
    return {"frames": frames, "draws": draws, "mean": float(a.mean()),
            "sd": float(a.std(ddof=1)), "p05": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min())}


def load_ears(val_ds, test_ds, limit, use_cache=True):
    """Reuse the cached EAR pass if it covers the full splits; otherwise run MediaPipe."""
    if use_cache and os.path.exists(RAW_CACHE):
        raw = json.load(open(RAW_CACHE))
        if len(raw["val_ears"]) == len(val_ds) and len(raw["test_ears"]) == len(test_ds):
            print(f"Reusing {RAW_CACHE} ({len(raw['val_ears'])} val, "
                  f"{len(raw['test_ears'])} test frames)")
            return (raw["val_ears"], raw["val_labels"],
                    raw["test_ears"], raw["test_labels"])
        print(f"{RAW_CACHE} does not cover the full splits -- re-running MediaPipe")
    ve, vl, _ = collect_ears(val_ds, limit, desc="EAR val")
    te, tl, _ = collect_ears(test_ds, limit, desc="EAR test")
    return ve, vl, te, tl


def main():
    ap = argparse.ArgumentParser(description="Per-person closure_ratio measurement")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--limit", type=int, default=999999,
                    help="Cap frames per split if the EAR pass has to be re-run")
    ap.add_argument("--no_cache", action="store_true",
                    help="Ignore results/ear_threshold_raw.json and re-run MediaPipe")
    ap.add_argument("--calibration_frames", type=int, default=60,
                    help="Window size PerclosTracker calibrates over")
    ap.add_argument("--draws", type=int, default=400,
                    help="Resamples for the calibration-window spread")
    args = ap.parse_args()

    _, val_ds, test_ds, classes, clean = build_datasets(
        "fatigue", args.data_root, augment=False)
    if not clean:
        print("WARNING: split is not subject-disjoint. A per-person ratio measured on a "
              "leaked split means nothing. Fix subject_of() first.")

    try:
        val_ears, val_labels, test_ears, test_labels = load_ears(
            val_ds, test_ds, args.limit, use_cache=not args.no_cache)
    except RuntimeError as e:
        print(f"SKIPPED: {e}")
        print("Face detection is required. Run this from the virtualenv -- see the "
              "Dependency constraints section of README.md.")
        return 1

    val_groups = subject_groups(val_ds, val_ears, val_labels)
    test_groups = subject_groups(test_ds, test_ears, test_labels)
    val_rows = profile(val_groups, classes)
    test_rows = profile(test_groups, classes)

    print("\nPer-subject, scored on that subject's frames alone. `ratio` divides by the "
          "open-eye\npercentile, which is what PerclosTracker measures; `ratio_all` "
          "divides by all frames.")
    print(f"{'split':<7}{'subj':<6}{'n':>7}{'p75 open':>10}{'p75 all':>10}{'own opt':>10}"
          f"{'own F1':>9}{'ratio':>8}{'ratio_all':>11}")
    for name, rows in (("val", val_rows), ("test", test_rows)):
        for s, r in rows.items():
            print(f"{name:<7}{s:<6}{r['n']:>7}{r['p75_open']:>10.4f}{r['p75_all']:>10.4f}"
                  f"{r['own_optimum']:>10.4f}{r['own_macro_f1']:>9.4f}"
                  f"{r['own_ratio']:>8.4f}{r['own_ratio_all_frames']:>11.4f}")

    def fit(key):
        v = [r[key] for r in val_rows.values()]
        return float(np.mean(v)), float(np.std(v, ddof=1))

    fitted, fitted_sd = fit("own_ratio")
    fitted_all, fitted_all_sd = fit("own_ratio_all_frames")
    all_ratios = [r["own_ratio"] for r in
                  list(val_rows.values()) + list(test_rows.values())]
    print(f"\nFitted on {len(val_rows)} validation subjects: closure_ratio = "
          f"{fitted:.4f} (sd {fitted_sd:.4f}). It used to ship {FORMER_RATIO}; "
          f"perclos.DEFAULT_CLOSURE_RATIO is now {DEFAULT_CLOSURE_RATIO}.")
    print(f"Against all-frame percentiles the same fit gives {fitted_all:.4f} "
          f"(sd {fitted_all_sd:.4f}) -- a different constant for a different denominator, "
          f"priced in the table below. The correct denominator is the noisier one.")
    print(f"Across all {len(all_ratios)} held-out subjects the ratio spans "
          f"{min(all_ratios):.4f}-{max(all_ratios):.4f} "
          f"(mean {np.mean(all_ratios):.4f}, sd {np.std(all_ratios, ddof=1):.4f}), so it "
          f"is far more person-invariant than the threshold it produces.")

    global_thr = FORMER_RATIO * p75(val_ears)
    open75 = {s: p75_open(e, l, classes) for s, (e, l) in test_groups.items()}
    schemes = [
        ("global 0.75 x p75(val pool)", [(e, l, global_thr) for e, l in test_groups.values()]),
        (f"global literature {DEFAULT_EAR_THRESHOLD}",
         [(e, l, DEFAULT_EAR_THRESHOLD) for e, l in test_groups.values()]),
        (f"per-person {FORMER_RATIO} (former default)",
         [(e, l, FORMER_RATIO * open75[s]) for s, (e, l) in test_groups.items()]),
        (f"per-person {fitted:.4f} (fitted on val)",
         [(e, l, fitted * open75[s]) for s, (e, l) in test_groups.items()]),
        (f"per-person {fitted_all:.4f} (wrong denominator)",
         [(e, l, fitted_all * open75[s]) for s, (e, l) in test_groups.items()]),
        ("per-person oracle (upper bound)",
         [(e, l, test_rows[s]["own_optimum"]) for s, (e, l) in test_groups.items()
          if s in test_rows]),
    ]
    print(f"\nTest split, pooled over {len(test_labels)} frames:")
    print(f"{'scheme':<40}{'macro-F1':>10}{'accuracy':>10}{'acc 95% CI':>20}")
    summary = {}
    for name, groups in schemes:
        f1, acc = pooled_scores(groups, classes)
        # Wilson rather than a seed spread: these thresholds have no seed. The only
        # sampling uncertainty is which test frames were drawn.
        lo, hi = wilson(acc, len(test_labels))
        summary[name] = {"macro_f1": f1, "accuracy": acc, "accuracy_ci95": [lo, hi]}
        print(f"{name:<40}{f1:>10.4f}{acc:>10.4f}{f'[{lo:.4f}, {hi:.4f}]':>20}")

    spread = window_spread(test_groups, classes, fitted,
                           args.calibration_frames, args.draws)
    print(f"\nWith the percentile taken from {args.calibration_frames} random OPEN-EYE "
          f"frames per person instead of all of them ({args.draws} resamples):")
    print(f"  macro-F1 {spread['mean']:.4f} +/- {spread['sd']:.4f}  "
          f"(5th-95th {spread['p05']:.4f}-{spread['p95']:.4f}, worst {spread['min']:.4f})")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "perclos_ratio.json")
    with open(out, "w") as f:
        json.dump({"classes": classes, "split_is_clean": clean,
                   "former_ratio": FORMER_RATIO, "current_default": DEFAULT_CLOSURE_RATIO,
                   "open_eye_class": OPEN_EYE_CLASS,
                   "fitted_ratio": fitted, "fitted_ratio_sd": fitted_sd,
                   # Same fit against an all-frame denominator. Not what ships; kept so
                   # the pooled quotients in ear_threshold.json have a comparable number.
                   "fitted_ratio_all_frames": fitted_all,
                   "fitted_ratio_all_frames_sd": fitted_all_sd,
                   "fitted_on": sorted(val_rows), "scored_on": sorted(test_rows),
                   "per_subject": {"val": val_rows, "test": test_rows},
                   "test_pooled": summary,
                   "calibration_window": spread}, f, indent=2)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
