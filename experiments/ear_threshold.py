"""
Fit the EAR closure threshold from data instead of guessing it.

Why this exists
---------------
Two numbers in this project were never measured, only asserted:

  1. `DEFAULT_EAR_THRESHOLD = 0.21`, taken from the blink-detection literature.
  2. `closure_ratio = 0.75` in PerclosTracker, which turns a person's open-eye baseline
     into their closure threshold. It was chosen because 0.75 sounded reasonable.

Neither can be settled by the baselines run alone, which scores one threshold at a time
and -- in the self-calibrating variant -- fits it on the very split it reports. This
script fits both, and does it without touching the test set:

  * sweep the threshold on the VALIDATION split, pick the best macro-F1
  * score that single choice on the test split, once
  * report the implied ratio (best_threshold / 75th percentile of the validation pool)

Fitting on validation and reporting on test is the whole point. Sweeping on test and
quoting the peak would be the same class of error as the leaked split this project was
rebuilt to remove -- it would report the best of ~200 tries as if it were one try.

Result, on full splits: `0.75 x p75` taken on validation and applied to test scores
0.6094 macro-F1, above the literature constant 0.21 at 0.5993 and above a threshold
fitted directly on validation at 0.5954. Run with `--limit 999999` to reproduce; the
default cap exists only to keep a smoke test quick.

Two things that ordering does NOT establish
-------------------------------------------
1. It is not evidence that the formula is a better rule. All five candidates sit on the
   rising side of the pooled curve -- the test optimum is 0.2284, above every honestly
   chosen threshold -- so whichever candidate is largest wins by arithmetic, and the
   ranking (self < fitted < literature < formula) is exactly the ranking by magnitude.
   Which candidate is largest depends on the subject mix: an earlier one-driver run put
   the pooled optimum at 0.2134 with the formula at 0.1778, and the formula lost. The
   effect is also small -- averaged per test driver, formula minus literature is +0.0097
   (sd 0.0040, positive for all four). Consistent, but four subjects cannot get a sign
   test below p = 0.0625, and it flips sign on the validation drivers, two of whose own
   optima (0.1860, 0.2070) sit below both candidates.

2. It does not validate `PerclosTracker.closure_ratio`. The implied ratio here is a
   property of a POOLED percentile and is not stable even as that: 0.2083 / 0.2860 =
   0.7285 on validation, but 0.2284 / 0.2687 = 0.8502 on test. Quoting only the first as
   "within 3 % of 0.75" picks the convenient side. More importantly `PerclosTracker`
   multiplies ONE PERSON's percentile, and the difference is in the numerator: the four
   validation drivers' own percentiles average 0.2739 against this pool's 0.2860, but
   their own best thresholds average 0.2592 against the 0.2083 fitted here, because one
   shared threshold is a compromise none of them would pick. Measured per person against
   the same all-frame denominator the ratio is 0.933; measured against the open-eye
   percentile `PerclosTracker` actually estimates it is 0.902. Neither is 0.75 -- see
   `experiments/perclos_ratio.py`, which also shows the shipped 0.75 bought nothing.

What it cannot answer
---------------------
This fits a GLOBAL threshold over still frames pooled across drivers, so it cannot say
anything about per-person calibration; `perclos_ratio.py` covers that. Neither script
reaches PERCLOS itself, which needs ordered frames with real timestamps.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.baselines import collect_ears, ear_predictions          # noqa: E402
from medisight.dataset_loader import build_datasets                    # noqa: E402
from medisight.evaluate import confusion_matrix, format_report, per_class_metrics  # noqa: E402

from medisight.paths import RESULTS_DIR  # noqa: E402


def score(ears, labels, classes, threshold):
    y_pred = ear_predictions(ears, classes, threshold)
    cm = confusion_matrix(np.array(labels), y_pred, len(classes))
    m = per_class_metrics(cm, classes)
    return {"threshold": float(threshold), "accuracy": m["accuracy"],
            "macro_f1": m["macro"]["f1"], "metrics": m, "cm": cm}


def sweep(ears, labels, classes, grid):
    """Score every candidate threshold on one already-extracted EAR pass."""
    return [score(ears, labels, classes, t) for t in grid]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--limit", type=int, default=3000,
                    help="Cap frames per split (MediaPipe runs once per image)")
    ap.add_argument("--steps", type=int, default=200,
                    help="Threshold grid resolution")
    args = ap.parse_args()

    _, val_ds, test_ds, classes, clean = build_datasets(
        "fatigue", args.data_root, augment=False)
    if not clean:
        print("WARNING: split is not subject-disjoint; a fitted threshold on a leaked "
              "split means nothing. Fix subject_of() first.")

    try:
        val_ears, val_labels, val_missed = collect_ears(val_ds, args.limit, desc="EAR val")
        test_ears, test_labels, test_missed = collect_ears(test_ds, args.limit,
                                                           desc="EAR test")
    except RuntimeError as e:
        print(f"SKIPPED: {e}")
        print("Face detection is required. Run this from the virtualenv -- see the "
              "Dependency constraints section of README.md.")
        return 1

    val_valid = [e for e in val_ears if e is not None]
    if not val_valid:
        print("SKIPPED: MediaPipe found no faces in the validation split.")
        return 1

    # Grid spans the observed EAR range rather than a fixed interval, so it adapts if
    # the landmark model or the crop geometry ever changes.
    lo, hi = float(np.percentile(val_valid, 1)), float(np.percentile(val_valid, 99))
    grid = np.linspace(lo, hi, args.steps)
    results = sweep(val_ears, val_labels, classes, grid)
    best = max(results, key=lambda r: r["macro_f1"])

    p75 = float(np.percentile(val_valid, 75))
    ratio = best["threshold"] / p75

    print(f"\nValidation: {len(val_labels)} frames, {val_missed} undetected, "
          f"75th pct EAR {p75:.4f}")
    print(f"Best threshold on validation: {best['threshold']:.4f}  "
          f"(macro-F1 {best['macro_f1']:.4f}, accuracy {best['accuracy']:.4f})")
    print(f"Implied pooled ratio = {best['threshold']:.4f} / {p75:.4f} = {ratio:.4f}  "
          f"(NOT PerclosTracker's closure_ratio -- see the docstring and "
          f"experiments/perclos_ratio.py)")

    # Reference points, scored on the same validation pass so the comparison is fair.
    refs = {"fitted": best["threshold"],
            "literature_0.21": 0.21,
            "current_formula_0.75xp75": 0.75 * p75}
    print("\nTest split -- each threshold chosen BEFORE seeing these labels:")
    print(f"{'variant':<26}{'threshold':>11}{'accuracy':>11}{'macro-F1':>11}")
    test_scores = {}
    for name, thr in refs.items():
        s = score(test_ears, test_labels, classes, thr)
        test_scores[name] = {k: s[k] for k in ("threshold", "accuracy", "macro_f1")}
        print(f"{name:<26}{thr:>11.4f}{s['accuracy']:>11.4f}{s['macro_f1']:>11.4f}")

    fitted = score(test_ears, test_labels, classes, best["threshold"])
    print()
    print(format_report(fitted["metrics"], classes, fitted["cm"],
                        title=f"fatigue / EAR @ {best['threshold']:.4f} (test)"))

    # Diagnostic only -- NOT used to choose anything. Sweeping the test split says how
    # far the validation-fitted threshold is from this split's optimum, which is the
    # measure of whether a global threshold transfers across subjects at all.
    test_curve = sweep(test_ears, test_labels, classes, grid)
    test_best = max(test_curve, key=lambda r: r["macro_f1"])
    test_p75 = float(np.percentile([e for e in test_ears if e is not None], 75))
    test_ratio = test_best["threshold"] / test_p75
    print(f"Diagnostic: test-split optimum is {test_best['threshold']:.4f} "
          f"(macro-F1 {test_best['macro_f1']:.4f}); validation picked "
          f"{best['threshold']:.4f}, which scores {fitted['macro_f1']:.4f} here.")
    # Both sides of the pooled ratio, so neither can be quoted alone. If the pooled
    # quotient were a constant these would agree; they differ by 17 %, which is the
    # measurement saying it is not one.
    print(f"Diagnostic: the same quotient on test is {test_best['threshold']:.4f} / "
          f"{test_p75:.4f} = {test_ratio:.4f}, against {ratio:.4f} on validation.")
    print(f"Diagnostic: 75th pct EAR is {p75:.4f} on validation vs {test_p75:.4f} on "
          f"test, so 0.75 x p75 is {0.75 * p75:.4f} or {0.75 * test_p75:.4f} depending "
          "purely on which subjects it was computed over.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "ear_threshold.json")
    with open(out, "w") as f:
        json.dump({"classes": classes, "split_is_clean": clean,
                   "val": {"n": len(val_labels), "undetected": val_missed,
                           "p75_ear": p75,
                           "curve": [{"threshold": r["threshold"],
                                      "accuracy": r["accuracy"],
                                      "macro_f1": r["macro_f1"]} for r in results],
                           "best": {k: best[k] for k in
                                    ("threshold", "accuracy", "macro_f1")}},
                   # Pooled quotients, reported for both splits because they disagree.
                   # Neither is PerclosTracker's per-person closure_ratio; see
                   # results/perclos_ratio.json for that.
                   "implied_pooled_ratio_val": ratio,
                   "implied_pooled_ratio_test": test_ratio,
                   "test": {"n": len(test_labels), "undetected": test_missed,
                            "p75_ear": test_p75,
                            "scores": test_scores,
                            "fitted_per_class": fitted["metrics"]["per_class"],
                            # Diagnostic curve: reports the transfer gap, never used
                            # to select a threshold.
                            "diagnostic_curve": [{"threshold": r["threshold"],
                                                  "accuracy": r["accuracy"],
                                                  "macro_f1": r["macro_f1"]}
                                                 for r in test_curve],
                            "diagnostic_best": {k: test_best[k] for k in
                                                ("threshold", "accuracy", "macro_f1")}}},
                  f, indent=2)
    print(f"Wrote {out}")

    # Raw EARs go in their own file so the summary above stays small enough to commit.
    # These let the sweep be re-analysed without another MediaPipe pass, which is most
    # of this script's runtime, but they are ~13k floats and are gitignored.
    raw_path = os.path.join(RESULTS_DIR, "ear_threshold_raw.json")
    with open(raw_path, "w") as f:
        json.dump({"val_ears": val_ears, "val_labels": val_labels,
                   "test_ears": test_ears, "test_labels": test_labels}, f)
    print(f"Wrote {raw_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
