"""
Baselines. Without these, "66% accuracy" is a number with nothing to compare it to.

Four of them, all scored on the subject-disjoint test split the trained models use. Two
of them cap how much of it they process -- HOG because LinearSVC gets slow, EAR because
MediaPipe runs once per image -- and those caps draw a seeded random subset, never a
contiguous head. See `subsample_indices`: a head slice of the DDD test split is one
driver out of four with a different class balance, so it is not the same test set and
the head-to-head numbers would not be comparable.

  majority   -- predict the most common training class. The floor. If a model cannot
                beat this it has learned nothing at all.
  hog_svm    -- HOG features + LinearSVC. The pre-deep-learning standard for face
                tasks, ~2005 technology. Beating it is the minimum bar for justifying
                a CNN.
  resnet18   -- ImageNet-pretrained ResNet18, fine-tuned. The honest test of whether
                the hand-rolled EmotionNet earns its place. It may well not.
  ear        -- (fatigue only) a plain threshold on Eye Aspect Ratio. No training data
                at all. If sixty-year-old geometry beats DrowsinessNet, that is the
                most interesting result in the project and it goes in the report.

A note on HOG: cv2.HOGDescriptor is not always there. It is present throughout OpenCV
4.x and in opencv-contrib-python 5.0, but absent from opencv-python / -headless 5.0.
Rather than pin an OpenCV version or silently skip the baseline, this file uses cv2's
when available and a NumPy implementation otherwise, so the number is reproducible on
any install. `--force_numpy_hog` pins the NumPy path if you want the two runs to be
byte-comparable across machines.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from medisight.dataset_loader import build_datasets
from medisight.evaluate import confusion_matrix, format_report, per_class_metrics

from medisight.paths import RESULTS_DIR  # noqa: E402


def subsample_indices(dataset, limit, seed=0):
    """
    Indices to score, as a seeded random subset rather than a contiguous head.

    `range(limit)` is wrong here and the reason is specific to how this project splits.
    ImageFolder sorts samples by class, and the subject-disjoint split hands out whole
    subjects, so index order is (subject, class)-clustered. Taking the first 3000 of the
    6529 DDD test frames yields A=2663 plus O=337 -- one driver, not the four the split
    contains -- and shifts the class balance from 54.5/45.5 to 58.3/41.7. Every metric
    computed on it then describes a different test set from the one the models are
    scored on, which silently breaks the head-to-head comparison the baselines exist for.

    `evaluate.robustness_sweep` already fixed this for its own subset; this is the same
    fix, applied where it was missed.
    """
    n = len(dataset)
    if limit is None or limit >= n:
        return list(range(n))
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=g)[:limit].tolist()


# =============================================================
# HOG
# =============================================================

def hog_numpy(img, cell=8, bins=9, block=2, eps=1e-7):
    """
    Dalal-Triggs HOG, NumPy. Unsigned gradients (0-180 deg), L2-Hys block normalization.

    Nearest-bin assignment rather than bilinear interpolation into neighbouring bins --
    a standard simplification that costs a little accuracy and is entirely adequate for
    a baseline. `img` is a 2-D float array.
    """
    img = np.asarray(img, dtype=np.float64)
    h, w = img.shape

    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]

    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    n_cy, n_cx = h // cell, w // cell
    hist = np.zeros((n_cy, n_cx, bins))
    bin_w = 180.0 / bins
    idx = np.minimum((ang / bin_w).astype(int), bins - 1)

    for cy in range(n_cy):
        for cx in range(n_cx):
            sl = (slice(cy * cell, (cy + 1) * cell), slice(cx * cell, (cx + 1) * cell))
            hist[cy, cx] = np.bincount(idx[sl].ravel(), weights=mag[sl].ravel(),
                                       minlength=bins)

    feats = []
    for by in range(n_cy - block + 1):
        for bx in range(n_cx - block + 1):
            v = hist[by:by + block, bx:bx + block].ravel()
            v = v / np.sqrt((v ** 2).sum() + eps ** 2)   # L2
            v = np.clip(v, 0, 0.2)                        # Hys clip
            v = v / np.sqrt((v ** 2).sum() + eps ** 2)   # renormalize
            feats.append(v)
    return np.concatenate(feats) if feats else np.zeros(0)


def _cv2_hog():
    """Return a configured cv2 HOGDescriptor, or None if this OpenCV lacks it."""
    try:
        import cv2
        if not hasattr(cv2, "HOGDescriptor"):
            return None
        return cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    except Exception:
        return None


def hog_features(dataset, size=64, limit=None, force_numpy=False):
    """
    HOG feature matrix for a dataset of normalized tensors.

    Undoes normalization, converts to 8-bit grayscale at `size`x`size`, then extracts.
    """
    import torch.nn.functional as Fnn

    desc = None if force_numpy else _cv2_hog()
    backend = "cv2.HOGDescriptor" if desc is not None else "numpy"

    idx = subsample_indices(dataset, limit)
    X, y = [], []
    for i in tqdm(idx, desc=f"HOG ({backend})", leave=False):
        img, label = dataset[i]
        t = img.detach().float()
        if t.shape[0] == 1:
            gray = t[0] * 0.5 + 0.5
        else:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            rgb = t * std + mean
            gray = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])
        gray = gray.clamp(0, 1)
        if gray.shape != (size, size):
            gray = Fnn.interpolate(gray[None, None], size=(size, size),
                                   mode="bilinear", align_corners=False)[0, 0]
        arr8 = (gray.numpy() * 255).astype(np.uint8)

        if desc is not None:
            X.append(desc.compute(arr8).ravel())
        else:
            X.append(hog_numpy(arr8.astype(np.float64)))
        y.append(int(label))

    return np.asarray(X), np.asarray(y), backend


# =============================================================
# Baselines
# =============================================================

def baseline_majority(train_ds, test_ds, classes):
    from collections import Counter
    counts = Counter(train_ds.targets)
    major = max(range(len(classes)), key=lambda c: counts.get(c, 0))
    y_true = np.asarray(test_ds.targets)
    y_pred = np.full_like(y_true, major)
    return y_true, y_pred, {"majority_class": classes[major]}


def baseline_hog_svm(train_ds, test_ds, classes, limit=None, force_numpy=False, seed=42):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    t0 = time.time()
    Xtr, ytr, backend = hog_features(train_ds, limit=limit, force_numpy=force_numpy)
    Xte, yte, _ = hog_features(test_ds, limit=None, force_numpy=force_numpy)

    clf = make_pipeline(StandardScaler(),
                        LinearSVC(C=1.0, max_iter=5000, random_state=seed))
    clf.fit(Xtr, ytr)
    y_pred = clf.predict(Xte)
    return yte, y_pred, {"hog_backend": backend, "feature_dim": int(Xtr.shape[1]),
                         "train_images": int(len(ytr)),
                         "fit_seconds": round(time.time() - t0, 1)}


def baseline_resnet18(task, train_ds, val_ds, test_ds, classes, device,
                      epochs=5, batch_size=32, lr=1e-3, workers=0):
    """Fine-tune an ImageNet-pretrained ResNet18. Needs network on first run."""
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import models as tvm

    model = tvm.resnet18(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    # 1-channel tasks: adapt the stem, summing RGB filters to preserve the response.
    sample, _ = train_ds[0]
    if sample.shape[0] == 1:
        old = model.conv1
        model.conv1 = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride,
                                old.padding, bias=False)
        with torch.no_grad():
            model.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    tl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers)

    for ep in range(epochs):
        model.train()
        tot = corr = 0
        for x, y in tqdm(tl, desc=f"resnet18 ep{ep+1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            crit(out, y).backward()
            opt.step()
            corr += (out.argmax(1) == y).sum().item()
            tot += y.size(0)
        print(f"  resnet18 epoch {ep+1}: train acc {corr/max(tot,1):.4f}")

    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(test_ds, batch_size=64, num_workers=workers):
            preds.append(model(x.to(device)).argmax(1).cpu())
            labels.append(y)
    return (torch.cat(labels).numpy(), torch.cat(preds).numpy(),
            {"epochs": epochs, "pretrained": True})


def collect_ears(ds, limit=None, desc="EAR"):
    """
    Run MediaPipe over a dataset and return (ears, labels, undetected).

    `ears[i]` is None where no face was found. Split out from baseline_ear because the
    MediaPipe pass is the expensive part and a threshold sweep needs to reuse one pass
    rather than re-detect per candidate threshold -- see experiments/ear_threshold.py.

    Raises RuntimeError if MediaPipe is unavailable, so callers can report the reason.
    """
    try:
        from medisight.face_detector import FaceDetector
    except Exception as e:
        raise RuntimeError(f"face_detector unavailable: {e}") from e

    from medisight.perclos import eye_aspect_ratio

    try:
        detector = FaceDetector()
    except Exception as e:
        raise RuntimeError(f"MediaPipe unavailable: {e}") from e

    idx = subsample_indices(ds, limit)
    ears, labels, undetected = [], [], 0

    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]

    for i in tqdm(idx, desc=desc, leave=False):
        img, label = ds[i]
        arr = img.detach().cpu().numpy()
        if arr.shape[0] == 1:
            rgb = np.repeat(arr, 3, axis=0) * 0.5 + 0.5
        else:
            rgb = arr * std + mean
        rgb8 = (np.clip(np.transpose(rgb, (1, 2, 0)), 0, 1) * 255).astype(np.uint8)
        bgr = rgb8[:, :, ::-1].copy()          # FaceDetector expects BGR

        lm = detector.get_landmarks(bgr)
        if lm is None:
            undetected += 1
            ears.append(None)
        else:
            h, w = bgr.shape[:2]
            ears.append(eye_aspect_ratio(lm, w, h))
        labels.append(int(label))

    return ears, labels, undetected


def ear_predictions(ears, classes, threshold):
    """Threshold a list of EARs (None = no face) into class indices."""
    drowsy_idx = classes.index("Drowsy") if "Drowsy" in classes else 0
    non_idx = 1 - drowsy_idx if len(classes) == 2 else 1
    # Undetected frames must still be scored. Predicting the majority class for them
    # is the honest choice -- dropping them would flatter the baseline.
    return np.array([drowsy_idx if (e is not None and e < threshold) else non_idx
                     for e in ears])


def baseline_ear(test_ds, classes, threshold=None, calibrate_ratio=0.75,
                 data_root="data", limit=None):
    """
    EAR threshold as a single-frame drowsiness classifier -- no training whatsoever.

    Needs MediaPipe to recover landmarks from each test image. Images that MediaPipe
    cannot find a face in are counted as failures and reported separately rather than
    quietly dropped: a detector that only works on easy frames is not a fair comparison.

    Only the SINGLE-FRAME threshold is scored here. PERCLOS is a temporal measure and
    the test frames are unordered, so it cannot be evaluated on this split -- see
    docs/UPGRADE.md 4.3.

    `calibrate_ratio` stays at 0.75 and is deliberately NOT `perclos.DEFAULT_CLOSURE_RATIO`.
    It multiplies a percentile taken over the whole split being scored, which is a pooled
    quantity; the tracker's constant multiplies one person's own percentile. This path
    exists to reproduce the self-calibrating row in docs/UPGRADE.md 4.3 (0.5679), which is the
    worst option there and the source of an earlier wrong conclusion. Changing the number
    would silently change what that row means. See experiments/perclos_ratio.py.
    """
    try:
        ears, labels, undetected = collect_ears(test_ds, limit=limit)
    except RuntimeError as e:
        return None, None, {"skipped": str(e)}

    n = len(labels)
    valid = [e for e in ears if e is not None]
    if not valid:
        return None, None, {"skipped": "MediaPipe detected no faces in any test image",
                            "undetected": undetected, "total": n}

    if threshold is None:
        # Calibrate against the population's open-eye baseline: the 75th percentile of
        # all observed EARs stands in for "typical open eye" without peeking at labels.
        threshold = calibrate_ratio * float(np.percentile(valid, 75))

    y_pred = ear_predictions(ears, classes, threshold)
    y_true = np.array(labels)

    return y_true, y_pred, {"threshold": float(threshold),
                            "undetected": undetected, "total": n,
                            "split_size": len(test_ds),
                            "sampled": "seeded random subset" if n < len(test_ds)
                                       else "full split",
                            "detection_rate": (n - undetected) / max(n, 1)}


# =============================================================
# CLI
# =============================================================

def _save(args, classes, clean, results):
    """
    Persist whatever has completed so far. Called after every baseline.

    Merges into the existing file rather than replacing it. Re-running one baseline --
    `--baseline ear` after a full run, say -- used to rewrite the file with that single
    key and silently drop the other three, which then vanished from the report tables.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.tag or args.model}_baselines.json")

    merged = {}
    if os.path.exists(out):
        try:
            with open(out) as f:
                prev = json.load(f)
            if prev.get("task") == args.model:
                merged = prev.get("baselines", {})
        except (OSError, ValueError):
            pass                       # unreadable or truncated: start clean
    merged.update(results)

    with open(out, "w") as f:
        json.dump({"task": args.model, "classes": classes,
                   "split_is_clean": clean, "baselines": merged}, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser(description="Baselines for MediSight-AI")
    ap.add_argument("--model", required=True, choices=["emotion", "fatigue", "pain"])
    ap.add_argument("--baseline", default="all",
                    choices=["all", "majority", "hog_svm", "resnet18", "ear"])
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--hog_limit", type=int, default=8000,
                    help="Cap training images for the SVM (LinearSVC gets slow)")
    ap.add_argument("--ear_limit", type=int, default=3000,
                    help="Cap test images for the EAR baseline (MediaPipe is per-image)")
    ap.add_argument("--ear_threshold", type=float, default=None,
                    help="Fixed EAR threshold. Default: 0.21, the literature value, "
                         "which experiments/ear_threshold.py measured to be within "
                         "0.006 macro-F1 of this split's optimum.")
    ap.add_argument("--ear_calibrate", action="store_true",
                    help="Score the 0.75 x 75th-percentile variant instead. It "
                         "calibrates on the very split it is scored on, which is the "
                         "worst of the measured options (0.5679 macro-F1). Applying the "
                         "same ratio to a percentile taken on VALIDATION is the best "
                         "(0.6094) -- see experiments/ear_threshold.py.")
    ap.add_argument("--tag", default=None,
                    help="Output tag. Default: the model name. Use this to score a "
                         "variant without overwriting the main baselines file.")
    ap.add_argument("--resnet_epochs", type=int, default=5)
    ap.add_argument("--force_numpy_hog", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds, val_ds, test_ds, classes, clean = build_datasets(
        args.model, args.data_root, augment=False)

    wanted = (["majority", "hog_svm", "resnet18"] if args.baseline == "all"
              else [args.baseline])
    if args.baseline == "all" and args.model == "fatigue":
        wanted.append("ear")

    results = {}
    for name in wanted:
        print(f"\n--- baseline: {name} ---")

        # Each baseline is isolated. One of them blowing up -- ResNet18 with no
        # network, MediaPipe missing for EAR -- must not discard the others, because
        # this runs unattended as part of the overnight sweep.
        try:
            if name == "majority":
                yt, yp, info = baseline_majority(train_ds, test_ds, classes)
            elif name == "hog_svm":
                yt, yp, info = baseline_hog_svm(train_ds, test_ds, classes,
                                                limit=args.hog_limit,
                                                force_numpy=args.force_numpy_hog)
            elif name == "resnet18":
                yt, yp, info = baseline_resnet18(args.model, train_ds, val_ds, test_ds,
                                                 classes, device,
                                                 epochs=args.resnet_epochs,
                                                 workers=args.workers)
            elif name == "ear":
                if args.model != "fatigue":
                    print("  EAR baseline only applies to the fatigue task -- skipping")
                    continue
                # None means "calibrate from this split", which is only wanted behind
                # the explicit flag -- see --ear_calibrate.
                thr = args.ear_threshold
                if thr is None and not args.ear_calibrate:
                    from medisight.perclos import DEFAULT_EAR_THRESHOLD
                    thr = DEFAULT_EAR_THRESHOLD
                yt, yp, info = baseline_ear(test_ds, classes, data_root=args.data_root,
                                            limit=args.ear_limit, threshold=thr)
            else:
                continue
        except Exception as e:                       # noqa: BLE001 - deliberate
            print(f"  FAILED: {type(e).__name__}: {e}")
            results[name] = {"failed": f"{type(e).__name__}: {e}"}
            _save(args, classes, clean, results)
            continue

        if yt is None:
            print(f"  SKIPPED: {info.get('skipped')}")
            results[name] = {"skipped": info.get("skipped"), **info}
            continue

        cm = confusion_matrix(yt, yp, len(classes))
        metrics = per_class_metrics(cm, classes)
        print(format_report(metrics, classes, cm, title=f"{args.model} / {name}"))
        results[name] = {"confusion_matrix": cm.tolist(), **metrics, "info": info}
        # Write after every baseline so a later crash cannot lose earlier results.
        _save(args, classes, clean, results)

    out = _save(args, classes, clean, results)
    print(f"\nBaselines -> {out}")

    print("\nSummary (test accuracy):")
    for k, v in results.items():
        if "accuracy" in v:
            print(f"  {k:<10} {v['accuracy']:.4f}")
        elif "failed" in v:
            print(f"  {k:<10} FAILED  ({v['failed']})")
        else:
            print(f"  {k:<10} skipped ({v.get('skipped')})")


if __name__ == "__main__":
    main()
