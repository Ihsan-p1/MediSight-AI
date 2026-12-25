"""
Score the eye measure on all 28 DDD people, without using any label of the person scored.

`perclos_ratio.py` scores four people and takes each person's open-eye level from frames
labelled awake. Here each person is left out in turn. The share is fitted on the other
people, and the person's own level is the 75th percentile of all their frames, labels
unread. The level still looks at the whole recording of the person before judging one
frame, which a running system cannot do. So the same is done with one fixed threshold for
everybody, the literature's 0.21, which looks at nobody first.

    python -m experiments.ear_by_person

Needs MediaPipe and the dataset, no checkpoint and no GPU. The eye pass takes a few minutes and
is cached in results/ear_by_person_raw.json (not in git).
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.paths import RESULTS_DIR  # noqa: E402

RAW = os.path.join(RESULTS_DIR, "ear_by_person_raw.json")
OUT = os.path.join(RESULTS_DIR, "ear_by_person.json")
GRID = np.round(np.arange(0.10, 0.4501, 0.001), 4)
FIXED = 0.21
DROWSY = 0  # ImageFolder sorts "Drowsy" before "Non Drowsy"


def _confusion(ears, labels, threshold):
    """Rows are true, columns predicted. A frame without a face counts as not drowsy."""
    ears = np.array([np.nan if e is None else e for e in ears], dtype=float)
    labels, drowsy = np.asarray(labels), ears < threshold
    return np.array([[int((drowsy & (labels == k)).sum()), int((~drowsy & (labels == k)).sum())]
                     for k in (0, 1)])


def macro_f1(c):
    return float(np.mean([2 * c[i, i] / max(c[i].sum() + c[:, i].sum(), 1) for i in (0, 1)]))


def level(ears):
    return float(np.percentile([e for e in ears if e is not None], 75))


def own_share(ears, labels):
    """The person's best threshold as a share of their level. Reads labels: only for fitting."""
    best = max(GRID, key=lambda t: macro_f1(_confusion(ears, labels, t)))
    return float(best) / level(ears)


def thresholds(people):
    """{person: threshold}, each from the other people's labels and the person's own eyes."""
    shares = {p: own_share(e, y) for p, (e, y) in people.items() if len(set(y)) == 2}
    return {p: float(np.mean([s for o, s in shares.items() if o != p])) * level(e)
            for p, (e, _) in people.items()}


def measure():
    """{person: (ears, labels)}, one fresh face tracker per person."""
    if os.path.exists(RAW):
        with open(RAW) as f:
            return {p: tuple(v) for p, v in json.load(f).items()}
    from medisight.baselines import collect_ears
    from medisight.dataset_loader import SubsetWrapper, build_datasets, subject_of
    _, _, full, classes, clean = build_datasets("fatigue", augment=False)
    if not clean or classes[DROWSY] != "Drowsy":
        sys.exit(f"Cannot split by person: names readable {clean}, classes {classes}")
    subjects = [subject_of(path) for path, _ in full.base.samples]
    people = {}
    for p in sorted(set(subjects)):
        idx = [i for i, s in enumerate(subjects) if s == p]
        ears, labels, _ = collect_ears(SubsetWrapper(full.base, idx, full.transform), desc=p)
        people[p] = (ears, labels)
        print(f"{p}: {len(idx)} frames", flush=True)
    with open(RAW, "w") as f:
        json.dump(people, f)
    return people


def main():
    people = measure()
    limits = thresholds(people)
    total, fixed, rows = np.zeros((2, 2), int), np.zeros((2, 2), int), {}
    for p, (ears, labels) in people.items():
        c = _confusion(ears, labels, limits[p])
        total += c
        f = _confusion(ears, labels, FIXED)
        fixed += f
        rows[p] = {"n": len(labels), "drowsy_share": labels.count(DROWSY) / len(labels),
                   "accuracy": float(c.trace() / c.sum()), "threshold": limits[p],
                   "accuracy_fixed_threshold": float(f.trace() / f.sum())}
    acc = np.array([r["accuracy"] for r in rows.values()])
    result = {
        "people": len(rows), "frames": int(total.sum()),
        "accuracy_all_frames": float(total.trace() / total.sum()), "macro_f1_all_frames": macro_f1(total),
        "accuracy_mean_over_people": float(acc.mean()), "accuracy_sd_over_people": float(acc.std(ddof=1)),
        "always_drowsy": float(total[0].sum() / total.sum()),
        "missed_drowsy": float(total[0, 1] / total[0].sum()), "false_alarm": float(total[1, 0] / total[1].sum()),
        "fixed_threshold": {"threshold": FIXED, "accuracy_all_frames": float(fixed.trace() / fixed.sum()),
                            "macro_f1_all_frames": macro_f1(fixed)},
        "confusion_matrix": total.tolist(), "per_person": rows,
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "per_person"}, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
