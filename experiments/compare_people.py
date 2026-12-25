"""
Compare DrowsinessNet and the eye measure person by person.

Reads results/person_folds.json and results/ear_by_person.json, needs no dataset or GPU. The
intervals resample people, not frames: frames of one person are near-duplicates. They treat the
people as independent, although the four of one round share a network.

    python -m experiments.compare_people
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.paths import RESULTS_DIR  # noqa: E402


def interval(values, draws=20000, seed=0):
    values, rng = np.asarray(values), np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (draws, len(values)))].mean(1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def main():
    with open(os.path.join(RESULTS_DIR, "person_folds.json")) as f:
        runs = json.load(f)["runs"]
    with open(os.path.join(RESULTS_DIR, "ear_by_person.json")) as f:
        rows = json.load(f)["per_person"]
    eyes = {p: r["accuracy"] for p, r in rows.items()}
    drowsy = {p: r["drowsy_share"] for p, r in rows.items()}  # what always answering "drowsy" scores
    fixed = {p: r["accuracy_fixed_threshold"] for p, r in rows.items()}
    net = {p: r["accuracy"] for name, run in runs.items() if name.startswith("fold")
           for p, r in run["per_person"].items()}
    if sorted(net) != sorted(eyes):
        sys.exit("The two results do not cover the same people; finish both experiments first.")
    people = sorted(net)
    a, b, c, d = (np.array([x[p] for p in people]) for x in (net, eyes, drowsy, fixed))
    result = {"people": len(people), "eye_measure_better_for": int((b > a).sum()),
              "fixed_threshold_better_for": int((d > a).sum())}
    for name, values in (("network", a), ("eye_measure", b), ("always_drowsy", c), ("eye_measure_minus_network", b - a),
                         ("network_minus_always_drowsy", a - c), ("eye_measure_minus_always_drowsy", b - c),
                         ("fixed_threshold", d), ("fixed_threshold_minus_network", d - a)):
        result[name] = {"mean_over_people": float(np.mean(values)), "ci95": interval(values)}
    result["below_half"] = {"network": int((a < .5).sum()), "eye_measure": int((b < .5).sum())}
    out = os.path.join(RESULTS_DIR, "compare_people.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
