"""
Seed variance: how much of a reported score is the model, and how much is luck?

Why this exists
---------------
Every headline number in this project came from a single training run at seed 42,
and the checkpoint behind it was chosen by "best validation accuracy". That is only
a fair summary if validation accuracy is a stable signal. On DDD it is not: the
fatigue run reaches 0.9888 training accuracy in epoch 1 and its validation accuracy
then bounces between 0.338 and 0.842 across epochs with no trend. Picking the best
epoch off a curve like that is selection on noise, and the resulting test score
inherits that noise without showing it.

So each task is retrained at seeds 1, 2 and 3 under its shipped configuration, and
the original seed-42 run joins them as a fourth sample. This script reads those runs
and reports mean and standard deviation, which is what belongs in the report.

Two things the spread is for:
  1. Stating a headline score as mean +/- std instead of a single lucky draw.
  2. Checking whether a gap over a baseline actually clears the run-to-run spread.
     A 0.10 lead means nothing when the standard deviation is 0.08.

Usage: python -m experiments.seed_variance [--tasks emotion fatigue pain]
"""

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.paths import RESULTS_DIR  # noqa: E402

# The shipped run is tagged with the bare task name; the extra seeds carry a suffix.
SEED_TAGS = ["", "_s1", "_s2", "_s3"]


def load_runs(task):
    """Return (seed, test_acc, macro_f1, per_class_recall) for every seed of a task."""
    runs = []
    for suffix in SEED_TAGS:
        tag = task + suffix
        train_path = os.path.join(RESULTS_DIR, f"{tag}.json")
        eval_path = os.path.join(RESULTS_DIR, f"{tag}_eval.json")
        if not (os.path.exists(train_path) and os.path.exists(eval_path)):
            continue
        with open(train_path) as f:
            train = json.load(f)
        with open(eval_path) as f:
            ev = json.load(f)
        runs.append({
            "tag": tag,
            "seed": train["config"]["seed"],
            "best_val_acc": train["best_val_acc"],
            "test_acc": ev["accuracy"],
            "macro_f1": ev["macro"]["f1"],
            "n_test": sum(sum(row) for row in ev["confusion_matrix"]),
            "recall": {c: v["recall"] for c, v in ev["per_class"].items()},
        })
    return sorted(runs, key=lambda r: r["seed"])


def spread(values):
    """mean, std, min, max -- std is the sample std, so it needs at least two runs."""
    if len(values) < 2:
        return {"mean": values[0], "std": 0.0, "min": values[0], "max": values[0]}
    return {"mean": statistics.mean(values), "std": statistics.stdev(values),
            "min": min(values), "max": max(values)}


def wilson(p, n, z=1.96):
    """
    95 % Wilson interval for an accuracy of `p` over `n` test items.

    Seed spread and this are different uncertainties and neither substitutes for the
    other. Seed spread says how much the number moves if you retrain; this says how much
    it moves if you had drawn a different test set of the same size. On pain's 78 images
    the second one dominates -- a 15-point macro-F1 gap there is about six images -- and
    reporting only the seed spread makes a small-sample verdict look firmer than it is.
    """
    if not n:
        return (0.0, 1.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(task, runs):
    classes = sorted(runs[0]["recall"])
    # The shipped run is the one carrying the bare task tag, which is not runs[0]:
    # runs are sorted by seed and the shipped seed (42) sorts last.
    shipped = next((r for r in runs if r["tag"] == task), None)
    summary = {
        "task": task,
        "seeds": [r["seed"] for r in runs],
        "shipped_seed": shipped["seed"] if shipped else None,
        "best_val_acc": spread([r["best_val_acc"] for r in runs]),
        "test_acc": spread([r["test_acc"] for r in runs]),
        "macro_f1": spread([r["macro_f1"] for r in runs]),
        "recall": {c: spread([r["recall"][c] for r in runs]) for c in classes},
    }

    n_test = runs[0]["n_test"]
    lo, hi = wilson(summary["test_acc"]["mean"], n_test)
    summary["n_test"] = n_test
    summary["test_acc_ci95"] = [lo, hi]

    # The shipped checkpoint is one specific draw. Saying where it sits in the spread
    # is the difference between reporting a result and cherry-picking one.
    if shipped and summary["test_acc"]["std"] > 0:
        z = (shipped["test_acc"] - summary["test_acc"]["mean"]) / summary["test_acc"]["std"]
        summary["shipped_test_acc"] = shipped["test_acc"]
        summary["shipped_z"] = z
    return summary


def print_task(task, runs, summary):
    classes = sorted(runs[0]["recall"])
    print(f"\n{task} -- {len(runs)} seeds")
    print("=" * 60)
    head = f"{'seed':>5} {'best_val':>9} {'test_acc':>9} {'macro_f1':>9}"
    head += "".join(f"{('rec ' + c)[:11]:>12}" for c in classes)
    print(head)
    for r in runs:
        line = (f"{r['seed']:>5} {r['best_val_acc']:>9.4f} "
                f"{r['test_acc']:>9.4f} {r['macro_f1']:>9.4f}")
        line += "".join(f"{r['recall'][c]:>12.3f}" for c in classes)
        print(line)

    print("-" * 60)
    for key in ("best_val_acc", "test_acc", "macro_f1"):
        s = summary[key]
        print(f"  {key:<13} {s['mean']:.4f} +/- {s['std']:.4f} "
              f"(min {s['min']:.4f}, max {s['max']:.4f})")
    for c in classes:
        s = summary["recall"][c]
        print(f"  recall {c:<7} {s['mean']:.4f} +/- {s['std']:.4f} "
              f"(min {s['min']:.4f}, max {s['max']:.4f})")

    lo, hi = summary["test_acc_ci95"]
    half = (hi - lo) / 2
    print(f"\n  Test set is {summary['n_test']} images: 95% Wilson interval on the mean "
          f"accuracy is {lo:.4f}-{hi:.4f} (+/-{half:.4f}).")
    if half > summary["test_acc"]["std"]:
        print("  That is WIDER than the seed spread -- test-set size, not seed choice, "
              "is the limiting uncertainty here.")

    if "shipped_z" in summary:
        z = summary["shipped_z"]
        where = "above" if z >= 0 else "below"
        print(f"\n  Shipped checkpoint (seed {summary['shipped_seed']}): "
              f"{summary['shipped_test_acc']:.4f}, {abs(z):.2f} sd {where} the mean.")


def compare_baselines(task, summary):
    """Flag baseline leads that do not clear the seed spread."""
    path = os.path.join(RESULTS_DIR, f"{task}_baselines.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        baselines = json.load(f)["baselines"]

    # A baseline that was skipped or crashed has no "macro" key -- MediaPipe missing
    # makes EAR skip, and this used to KeyError on the sort and take the whole summary
    # with it. Report the omission instead of dying on it.
    scored = {k: v for k, v in baselines.items() if "macro" in v}
    for name in sorted(set(baselines) - set(scored)):
        reason = baselines[name].get("skipped") or baselines[name].get("failed", "no result")
        print(f"    {name:<12} not scored ({reason})")

    mean, std = summary["macro_f1"]["mean"], summary["macro_f1"]["std"]
    print(f"\n  macro-F1 vs baselines (ours {mean:.4f} +/- {std:.4f}):")
    for name, b in sorted(scored.items(), key=lambda kv: -kv[1]["macro"]["f1"]):
        lead = mean - b["macro"]["f1"]
        # One standard deviation is a deliberately lenient bar. A lead that cannot
        # clear even that is indistinguishable from which seed happened to be drawn.
        verdict = "clears spread" if abs(lead) > std else "WITHIN SPREAD -- not a real gap"
        sign = "+" if lead >= 0 else ""
        print(f"    {name:<12} {b['macro']['f1']:.4f}   lead {sign}{lead:.4f}   {verdict}")


def main():
    ap = argparse.ArgumentParser(description="Seed-variance summary across runs")
    ap.add_argument("--tasks", nargs="+", default=["emotion", "fatigue", "pain"])
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "seed_variance.json"))
    args = ap.parse_args()

    summaries = {}
    for task in args.tasks:
        runs = load_runs(task)
        if not runs:
            print(f"{task}: no runs found -- skipping", file=sys.stderr)
            continue
        if len(runs) < 2:
            print(f"{task}: only {len(runs)} run, no spread to report", file=sys.stderr)
        summary = summarise(task, runs)
        summaries[task] = summary
        print_task(task, runs, summary)
        compare_baselines(task, summary)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nSummary -> {args.out}")


if __name__ == "__main__":
    main()
