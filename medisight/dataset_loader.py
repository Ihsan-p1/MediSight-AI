"""
Data loading for MediSight-AI.

The important thing in this file is `subject_of()` and the subject-disjoint splitting
built on top of it. DDD is video frames: consecutive frames of the same driver are
near-duplicates, so a random split puts near-copies of test images into training and
the reported accuracy becomes meaningless (this is why fatigue previously read 99.97%).
Splitting by subject is the only way those numbers mean anything.

If the filename parser cannot find subjects, this module says so loudly and refuses to
pretend the resulting split is clean. See `_report_subjects`.
"""

import os
import re
import random
from collections import Counter, defaultdict

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Reproducible splits. Changing this changes every reported number.
SPLIT_SEED = 1337

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================
# Subject identification
# =============================================================

# Ordered by specificity: the first pattern that matches wins.
_SUBJECT_PATTERNS = [
    # CK+ / CK+48: "S010_006_00000017.png" -> "S010"
    (re.compile(r"^(S\d+)_", re.IGNORECASE), "ck+ (S###_)"),
    # "subject_12_...", "subject12_..."
    (re.compile(r"^subject[_-]?(\d+)", re.IGNORECASE), "subject##"),
    # "p03_...", "s03-...", "d12_..." - single letter + digits + separator
    (re.compile(r"^([a-z]\d+)[_\-.]", re.IGNORECASE), "letter+digits+sep"),
    # DDD-style "A0001.png" / "a0001.png": leading alpha run is the subject tag
    (re.compile(r"^([a-z]+)\d+", re.IGNORECASE), "alpha-prefix"),
]


def subject_of(path):
    """
    Best-effort subject id for one image path.

    Tries, in order:
      1. a directory component that looks like a subject folder
      2. the filename patterns above
      3. None  (caller decides what to do about it)

    Returns a string id, or None if nothing plausible was found.
    """
    parts = os.path.normpath(path).split(os.sep)
    stem = os.path.splitext(parts[-1])[0]

    # 1. A parent directory that looks like a subject (but not a class folder).
    #    Class folders are things like "Drowsy" / "happy" / "disgust"; subject
    #    folders look like "S010", "subject_04", "p12".
    for part in reversed(parts[:-1]):
        for pattern, _ in _SUBJECT_PATTERNS[:3]:
            m = pattern.match(part + "_")  # add sep so "S010" matches "^(S\d+)_"
            if m:
                return m.group(1).upper()

    # 2. Filename patterns.
    for pattern, _ in _SUBJECT_PATTERNS:
        m = pattern.match(stem)
        if m:
            return m.group(1).upper()

    return None


def _report_subjects(samples, dataset_name):
    """
    Parse subjects for every sample and print a diagnostic.

    Returns (subject_ids, ok) where `ok` is False if the parse is not trustworthy
    enough to split on. When ok is False the caller MUST NOT claim a clean split.
    """
    paths = [p for p, _ in samples]
    subjects = [subject_of(p) for p in paths]
    n_unparsed = sum(1 for s in subjects if s is None)
    distinct = sorted({s for s in subjects if s is not None})

    # Need enough distinct subjects to form three non-empty disjoint groups
    # with any hope of balance. Fewer than 6 and a subject-wise split is a coin flip.
    ok = len(distinct) >= 6 and n_unparsed == 0

    if ok:
        print(f"  subject parse [{dataset_name}]: {len(distinct)} distinct subjects "
              f"from {len(paths)} files")
    else:
        sample_names = [os.path.basename(p) for p in paths[:5]]
        print("")
        print("  " + "!" * 68)
        print(f"  !!! WARNING: parsed only {len(distinct)} distinct subject ids "
              f"from {len(paths)} files")
        if n_unparsed:
            print(f"  !!! {n_unparsed} files matched no subject pattern at all")
        print(f"  !!! Sample filenames: {', '.join(sample_names)}")
        print(f"  !!! Falling back to RANDOM split -- TEST NUMBERS FROM THIS RUN ARE LEAKED")
        print(f"  !!! Fix subject_of() in medisight/dataset_loader.py before trusting any result.")
        print("  " + "!" * 68)
        print("")

    return subjects, ok


def _group_split(subjects, fractions=(0.7, 0.15, 0.15), seed=SPLIT_SEED):
    """
    Assign whole subjects to train/val/test.

    Greedy largest-first bin packing against the target sample counts, so a subject
    with 3000 frames does not silently swamp a split. Deterministic given `seed`.
    """
    by_subject = defaultdict(list)
    for idx, s in enumerate(subjects):
        by_subject[s].append(idx)

    order = sorted(by_subject.keys())
    rng = random.Random(seed)
    rng.shuffle(order)
    # Largest subjects placed first; ties broken by the shuffled order above.
    order.sort(key=lambda s: len(by_subject[s]), reverse=True)

    total = len(subjects)
    targets = [f * total for f in fractions]
    buckets = [[], [], []]
    counts = [0, 0, 0]

    for subj in order:
        idxs = by_subject[subj]
        # Place in whichever bucket is furthest below its target, in relative terms.
        deficits = [(counts[i] - targets[i]) / max(targets[i], 1) for i in range(3)]
        pick = deficits.index(min(deficits))
        buckets[pick].extend(idxs)
        counts[pick] += len(idxs)

    n_subj = [len({subjects[i] for i in b}) for b in buckets]
    print(f"  Subject-disjoint split: {len(order)} subjects -> "
          f"{n_subj[0]} train / {n_subj[1]} val / {n_subj[2]} test "
          f"({counts[0]}/{counts[1]}/{counts[2]} images)")

    # Hard guarantee, cheap to check, catastrophic if violated.
    tr, va, te = ({subjects[i] for i in b} for b in buckets)
    assert not (tr & va) and not (tr & te) and not (va & te), \
        "subject leak between splits -- this is a bug in _group_split"

    return buckets


def _random_split_indices(n, fractions=(0.7, 0.15, 0.15), seed=SPLIT_SEED):
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    a = int(fractions[0] * n)
    b = a + int(fractions[1] * n)
    return [idxs[:a], idxs[a:b], idxs[b:]]


# =============================================================
# Transforms
# =============================================================

def get_transforms(model_type, is_train=True, augment=True, size=None):
    """
    Transforms per model type.

    `augment` is separate from `is_train` so the augmentation ablation can turn
    augmentation off without turning off the training split.
    """
    if model_type in ("fatigue", "multitask"):
        target = size or 224
        core = [
            transforms.Resize((target, target)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    else:
        target = size or 48
        core = [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((target, target)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]

    if is_train and augment:
        core = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ] + core

    return transforms.Compose(core)


class SubsetWrapper(torch.utils.data.Dataset):
    """Applies a transform to an already-indexed subset of an untransformed ImageFolder."""

    def __init__(self, base, indices, transform=None):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __getitem__(self, i):
        x, y = self.base[self.indices[i]]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.indices)

    @property
    def targets(self):
        return [self.base.targets[i] for i in self.indices]


# =============================================================
# Class weights
# =============================================================

def class_weights(dataset, num_classes):
    """
    Inverse-frequency weights computed from the TRAIN SPLIT ONLY.

    Using the full dataset here would leak test-set class distribution into training,
    which is a subtle version of the same mistake this file exists to prevent.

    Normalised to mean 1.0 so the loss scale (and therefore a sensible learning rate)
    does not shift when weighting is toggled -- otherwise the ablation would be
    confounded by an effective LR change.
    """
    counts = Counter(dataset.targets if hasattr(dataset, "targets") else
                     [y for _, y in dataset])
    freqs = torch.tensor([max(counts.get(c, 0), 1) for c in range(num_classes)],
                         dtype=torch.float)
    w = freqs.sum() / freqs
    return w / w.mean()


# =============================================================
# Dataloaders
# =============================================================

def _resolve_dir(model_type, data_root):
    if model_type == "emotion":
        return os.path.join(data_root, "emotion")
    if model_type == "fatigue":
        return os.path.join(data_root, "fatigue")
    if model_type == "pain":
        return os.path.join(data_root, "pain", "processed_proxy")
    raise ValueError(f"Unknown model type: {model_type}")


def build_datasets(model_type, data_root="data", augment=True, subsample=1.0, size=None):
    """
    Returns (train_ds, val_ds, test_ds, classes, split_is_clean).

    `split_is_clean` is False when subject parsing failed and we fell back to a random
    split. Callers should propagate that flag into any results they write out.
    """
    train_tf = get_transforms(model_type, is_train=True, augment=augment, size=size)
    eval_tf = get_transforms(model_type, is_train=False, augment=False, size=size)

    data_dir = _resolve_dir(model_type, data_root)

    if model_type == "emotion":
        # FER2013 ships an official train/test partition -- use it. The images are
        # independent stills scraped from the web, not video frames, so a random
        # train/val split inside the train folder does not create near-duplicate leakage.
        train_full = datasets.ImageFolder(os.path.join(data_dir, "train"))
        test_raw = datasets.ImageFolder(os.path.join(data_dir, "test"))

        n = len(train_full)
        idxs = list(range(n))
        random.Random(SPLIT_SEED).shuffle(idxs)
        cut = int(0.8 * n)
        tr_idx, va_idx = idxs[:cut], idxs[cut:]

        print(f"  FER2013: official train/test split; "
              f"train folder divided {len(tr_idx)}/{len(va_idx)} into train/val")

        train_ds = SubsetWrapper(train_full, tr_idx, train_tf)
        val_ds = SubsetWrapper(train_full, va_idx, eval_tf)
        test_ds = SubsetWrapper(test_raw, range(len(test_raw)), eval_tf)
        classes = train_full.classes
        clean = True

    else:
        full = datasets.ImageFolder(data_dir)
        subjects, ok = _report_subjects(full.samples, model_type)

        if ok:
            buckets = _group_split(subjects)
        else:
            buckets = _random_split_indices(len(full))
        clean = ok

        train_ds = SubsetWrapper(full, buckets[0], train_tf)
        val_ds = SubsetWrapper(full, buckets[1], eval_tf)
        test_ds = SubsetWrapper(full, buckets[2], eval_tf)
        classes = full.classes

    if subsample < 1.0:
        # Train split only. Val and test stay full so every ablation row and every
        # final run is scored on exactly the same test set.
        k = max(1, int(len(train_ds) * subsample))
        keep = list(range(len(train_ds)))
        random.Random(SPLIT_SEED).shuffle(keep)
        train_ds = SubsetWrapper(train_ds.base,
                                 [train_ds.indices[i] for i in sorted(keep[:k])],
                                 train_ds.transform)
        print(f"  SUBSAMPLED train split to {subsample:.0%} -> {len(train_ds)} images "
              f"(val/test left at full size)")

    return train_ds, val_ds, test_ds, classes, clean


def get_dataloaders(model_type, data_root="data", batch_size=32, num_workers=4,
                    pin_memory=True, augment=True, subsample=1.0, size=None):
    """
    Backwards-compatible entry point.

    Returns (train_loader, val_loader, test_loader, num_classes, meta) where meta
    carries the class names, the clean-split flag and the train-split class counts.
    """
    train_ds, val_ds, test_ds, classes, clean = build_datasets(
        model_type, data_root, augment=augment, subsample=subsample, size=size)

    loader_args = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    counts = Counter(train_ds.targets)
    print(f"Loaded {model_type}: {len(train_ds)} train, {len(val_ds)} val, {len(test_ds)} test")
    print(f"Classes: {classes}")
    print("Train class counts: " +
          ", ".join(f"{classes[c]}={counts.get(c, 0)}" for c in range(len(classes))))

    meta = {
        "classes": classes,
        "split_is_clean": clean,
        "train_class_counts": {classes[c]: counts.get(c, 0) for c in range(len(classes))},
        "train_dataset": train_ds,
    }
    return train_loader, val_loader, test_loader, len(classes), meta


# =============================================================
# Multi-task round-robin loader
# =============================================================

class RoundRobinLoader:
    """
    Yields (task_name, inputs, labels), cycling one batch per task in turn.

    Each batch comes from a single dataset and updates the shared encoder plus that
    task's head only -- there are no samples shared across the three datasets, so a
    genuinely joint batch is not possible.

    Length is driven by the LONGEST task; shorter tasks wrap around. That means the
    small datasets (CK+, ~1000 images) are revisited many times per "epoch" while
    FER2013 is seen once. That is deliberate -- it keeps the heads balanced -- but it
    does mean the small tasks see far more gradient steps per epoch than they would
    training alone, so their effective epoch count is much higher. Worth remembering
    when reading the multi-task ablation.
    """

    def __init__(self, loaders):
        # dict: task name -> DataLoader
        self.loaders = loaders
        self.task_names = list(loaders.keys())

    def __len__(self):
        return max(len(dl) for dl in self.loaders.values()) * len(self.task_names)

    def __iter__(self):
        iters = {name: iter(dl) for name, dl in self.loaders.items()}
        steps = max(len(dl) for dl in self.loaders.values())
        for _ in range(steps):
            for name in self.task_names:
                try:
                    x, y = next(iters[name])
                except StopIteration:
                    iters[name] = iter(self.loaders[name])
                    x, y = next(iters[name])
                yield name, x, y


def get_multitask_dataloaders(data_root="data", batch_size=32, num_workers=4,
                              pin_memory=True, augment=True, subsample=1.0):
    """
    Build round-robin train/val/test loaders over all three tasks at 224x224 RGB.

    Everything is standardised to 224x224 RGB so one encoder can serve all three
    heads. FER2013 is upsampled 4.7x from 48x48, which may cost emotion accuracy --
    that is the stated risk of this design, and the ablation is what settles it.
    """
    tasks = {}
    meta_all = {}
    for task in ("emotion", "fatigue", "pain"):
        tr, va, te, classes, clean = build_datasets(
            task, data_root, augment=augment, subsample=subsample, size=224)
        # Force the 224 RGB spec regardless of the task's native transform.
        tr.transform = get_transforms("multitask", True, augment, 224)
        va.transform = get_transforms("multitask", False, False, 224)
        te.transform = get_transforms("multitask", False, False, 224)
        tasks[task] = (tr, va, te)
        meta_all[task] = {"classes": classes, "split_is_clean": clean,
                          "num_classes": len(classes)}

    loader_args = {"batch_size": batch_size, "num_workers": num_workers,
                   "pin_memory": pin_memory, "persistent_workers": num_workers > 0}

    train = RoundRobinLoader({t: DataLoader(v[0], shuffle=True, **loader_args)
                              for t, v in tasks.items()})
    val = {t: DataLoader(v[1], shuffle=False, **loader_args) for t, v in tasks.items()}
    test = {t: DataLoader(v[2], shuffle=False, **loader_args) for t, v in tasks.items()}

    return train, val, test, meta_all
