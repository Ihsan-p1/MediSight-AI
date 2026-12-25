"""
Two questions about DrowsinessNet that four test people cannot answer.

1. How does the score change from person to person? The 28 DDD people are dealt into seven
   groups of four. Seven networks are trained; each is tested on one group, picks its epoch
   on the next group and learns from the other 20 people. Everybody is tested exactly once.
2. How much of the withdrawn 99.97 % is the leak? One more network is trained with the same
   code, epochs and seed, but split at random by frame, as the first version did.

    python -m experiments.person_folds            # all eight, resumable, about 2.7 h on an RTX 3050
    python -m experiments.person_folds --only 0   # one fold

The groups were fixed before any of these networks was trained. Training settings are those
of the published drowsiness runs (15 epochs, batch 32, Adam 0.001, seed 42).
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.paths import CHECKPOINTS_DIR, RESULTS_DIR  # noqa: E402

FOLDS = 7
SEED = 42
FOLD_SEED = 1337
OUT = os.path.join(RESULTS_DIR, "person_folds.json")


def make_folds(subjects, k=FOLDS, seed=FOLD_SEED):
    """
    Deal whole people into k groups: sorted by number of frames, then one of each block of k
    people to every group at random, so that no group holds only large recordings.
    """
    sizes = {p: subjects.count(p) for p in sorted(set(subjects))}
    order = sorted(sizes, key=lambda p: (-sizes[p], p))
    rng, groups = random.Random(seed), [[] for _ in range(k)]
    for at in range(0, len(order), k):
        block = order[at:at + k]
        rng.shuffle(block)
        for g, p in enumerate(block):
            groups[g].append(p)
    return [{"test": groups[i], "val": groups[(i + 1) % k]} for i in range(k)]


def fold_indices(subjects, fold):
    """(train, val, test) frame indices of one fold."""
    val, test = set(fold["val"]), set(fold["test"])
    assert not val & test, "a person is in two groups"
    parts = ([], [], [])
    for i, p in enumerate(subjects):
        parts[2 if p in test else 1 if p in val else 0].append(i)
    return parts


def by_person(subjects, labels, predictions):
    rows = {}
    for p in sorted(set(subjects)):
        y = [(a, b) for s, a, b in zip(subjects, labels, predictions) if s == p]
        rows[p] = {"n": len(y), "accuracy": sum(a == b for a, b in y) / len(y),
                   "drowsy_share": sum(a == 0 for a, _ in y) / len(y)}
    return rows


def train(name, parts, base, subjects, epochs, workers, keep=True):
    """Train one network as scripts/train.py does and return its scores on parts[2]."""
    import torch
    from torch.utils.data import DataLoader
    from medisight.dataset_loader import SubsetWrapper, get_transforms
    from medisight.models import DrowsinessNet
    from scripts.train import run_epoch, set_seed

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf = get_transforms("fatigue", is_train=True)
    eval_tf = get_transforms("fatigue", is_train=False)
    args = {"batch_size": 32, "num_workers": workers, "pin_memory": device.type == "cuda",
            "persistent_workers": workers > 0}
    loaders = [DataLoader(SubsetWrapper(base, idx, train_tf if i == 0 else eval_tf), shuffle=i == 0, **args)
               for i, idx in enumerate(parts)]
    model = DrowsinessNet(num_classes=2, pretrained=True).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    path = os.path.join(CHECKPOINTS_DIR, f"person_folds_{name}.pth")
    best_state = None
    best, best_epoch, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        _, tr = run_epoch(model, loaders[0], criterion, optimizer, device, scaler, train=True)
        _, va = run_epoch(model, loaders[1], criterion, optimizer, device, None, train=False)
        history.append([round(tr, 4), round(va, 4)])
        print(f"{name}  epoch {epoch:2}/{epochs}  train {tr:.4f}  val {va:.4f}  {time.time() - t0:.0f} s", flush=True)
        if va > best:
            best, best_epoch = va, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if keep:
                os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
                torch.save(best_state, path)
    model.load_state_dict(best_state)
    model.eval()
    predictions = []
    with torch.no_grad():
        for x, _ in loaders[2]:
            predictions.extend(model(x.to(device)).argmax(1).tolist())
    labels = [base.targets[i] for i in parts[2]]
    people = [subjects[i] for i in parts[2]]
    c = [[sum(a == i and b == j for a, b in zip(labels, predictions)) for j in (0, 1)] for i in (0, 1)]
    return {"best_val_accuracy": best, "best_epoch": best_epoch, "history": history, "frames": len(labels),
            "accuracy": sum(a == b for a, b in zip(labels, predictions)) / len(labels),
            "confusion_matrix": c, "per_person": by_person(people, labels, predictions)}


def summary(runs):
    folds = [r for n, r in runs.items() if n.startswith("fold")]
    if len(folds) < FOLDS:
        return None
    c = np.sum([r["confusion_matrix"] for r in folds], axis=0)
    acc = np.array([p["accuracy"] for r in folds for p in r["per_person"].values()])
    return {"people": len(acc), "frames": int(c.sum()), "accuracy_all_frames": float(c.trace() / c.sum()),
            "macro_f1_all_frames": float(np.mean([2 * c[i, i] / (c[i].sum() + c[:, i].sum()) for i in (0, 1)])),
            "accuracy_mean_over_people": float(acc.mean()), "accuracy_sd_over_people": float(acc.std(ddof=1)),
            "always_drowsy": float(c[0].sum() / c.sum()),
            "missed_drowsy": float(c[0, 1] / c[0].sum()), "false_alarm": float(c[1, 0] / c[1].sum())}


def main():
    ap = argparse.ArgumentParser(description="Every person tested once, and the leaky split repeated")
    ap.add_argument("--only", help="0 to 6, or random")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry_run", action="store_true", help="one epoch on few frames, saves nothing")
    a = ap.parse_args()

    from medisight.dataset_loader import _random_split_indices, build_datasets, subject_of
    _, _, test_ds, classes, clean = build_datasets("fatigue", augment=False)
    if not clean or classes[0] != "Drowsy":
        sys.exit(f"Cannot split by person: names readable {clean}, classes {classes}")
    base = test_ds.base
    subjects = [subject_of(path) for path, _ in base.samples]
    jobs = {"random": _random_split_indices(len(subjects))}
    folds = make_folds(subjects)
    jobs.update({f"fold{i}": fold_indices(subjects, f) for i, f in enumerate(folds)})
    if a.only is not None:
        name = a.only if a.only == "random" else f"fold{int(a.only)}"
        jobs = {name: jobs[name]}
    if a.dry_run:
        rng = random.Random(0)
        for name, parts in jobs.items():
            r = train("dryrun_" + name, [rng.sample(p, 320) for p in parts], base, subjects, 1, a.workers, keep=False)
            print(name, {k: v for k, v in r.items() if k != "per_person"})
        return

    result = {"settings": {"epochs": a.epochs, "seed": SEED, "fold_seed": FOLD_SEED, "batch_size": 32, "lr": 0.001},
              "folds": folds, "runs": {}}
    if os.path.exists(OUT):
        with open(OUT) as f:
            old = json.load(f)
        if old["settings"] != result["settings"] or old["folds"] != folds:
            sys.exit(f"{OUT} was made with other settings; move it away first")
        result["runs"] = old["runs"]
    for name, parts in jobs.items():
        if name in result["runs"]:
            print(f"{name}: already done, {result['runs'][name]['accuracy']:.4f}")
            continue
        t0 = time.time()
        print(f"\n=== {name}: {'/'.join(str(len(p)) for p in parts)} frames ===", flush=True)
        run = train(name, parts, base, subjects, a.epochs, a.workers)
        run["minutes"] = round((time.time() - t0) / 60, 1)
        result["runs"][name] = run
        result["all_people"] = summary(result["runs"])
        with open(OUT + ".tmp", "w") as f:
            json.dump(result, f, indent=2)
        os.replace(OUT + ".tmp", OUT)
        print(f"=== {name}: test accuracy {run['accuracy']:.4f}, {run['minutes']} min ===", flush=True)
    print(json.dumps(result.get("all_people"), indent=2))


if __name__ == "__main__":
    main()
