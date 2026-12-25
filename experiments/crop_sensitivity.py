"""
Crop-padding sensitivity: does the guessed padding=0.1 actually match training?

The problem
-----------
Training crops come from ImageFolder -- FER2013 and CK+ ship pre-cropped, tight faces.
Inference crops come from MediaPipe via `FaceDetector.get_face_roi(padding=0.1)`, and
that 0.1 was a guess. Nobody ever checked it against the tightness of the training
crops. If the deployed crop is systematically looser or tighter than what the model
trained on, accuracy silently drops -- a domain shift introduced by a magic number.

Why this is simulated rather than measured directly
---------------------------------------------------
The obvious experiment is to re-detect faces in the test images with MediaPipe at
various padding values and score each. That is impossible here: FER2013 test images are
already 48x48 face crops, far too small and too tight for MediaPipe to find a face in.

So instead: apply a synthetic zoom sweep to the test set and measure accuracy against
effective crop tightness.

  padding > 0  -> replicate-pad the border, then resize back  (looser crop, zoom out)
  padding < 0  -> centre-crop, then resize back               (tighter crop, zoom in)

That produces a sensitivity curve. One thing comes out of it, and one thing does not:
  1. how steeply accuracy falls off with crop mismatch -- i.e. whether this matters at
     all, and whether it matters symmetrically. It does matter, and it is not symmetric.
  2. NOT the right padding. The peak lands at 0 because 0 is the only point that does no
     resampling, so the curve locates the simulation's fixed point rather than the crop
     tightness the models were trained on. See the caveat below and docs/REPORT.md 4.5.

Caveat worth stating: replicate padding is not the same as revealing real image content
that lies outside the crop. It approximates the *geometry* of a looser crop (the face
occupying a smaller fraction of the frame) without the real background. The peak
location is therefore informative; the absolute accuracies at large padding are
pessimistic.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from medisight.dataset_loader import build_datasets            # noqa: E402
from medisight.evaluate import collect_logits, load_model      # noqa: E402

from medisight.paths import CHECKPOINTS_DIR, RESULTS_DIR, figure  # noqa: E402


def rescale_crop(x, padding):
    """
    Re-crop a CHW tensor to simulate a different face-crop tightness, then resize
    back to the original resolution so the model sees its expected input size.

    padding is the fraction of the current size added (positive) or removed (negative)
    on every side.
    """
    if abs(padding) < 1e-9:
        return x

    c, h, w = x.shape
    ph, pw = int(round(h * padding)), int(round(w * padding))

    if padding > 0:
        # Replicate rather than zero-pad: a black frame is a corruption the model has
        # never seen, and would confound "looser crop" with "weird border".
        out = F.pad(x.unsqueeze(0), (pw, pw, ph, ph), mode="replicate")
    else:
        ph, pw = -ph, -pw
        if h - 2 * ph < 4 or w - 2 * pw < 4:
            raise ValueError(f"padding {padding} crops the image away entirely")
        out = x[:, ph:h - ph, pw:w - pw].unsqueeze(0)

    return F.interpolate(out, size=(h, w), mode="bilinear",
                         align_corners=False).squeeze(0)


class CropAdjusted(torch.utils.data.Dataset):
    def __init__(self, base, padding):
        self.base, self.padding = base, padding

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return rescale_crop(x, self.padding), y


def sweep(model, dataset, paddings, device, task=None, workers=0):
    rows = []
    for p in paddings:
        logits, labels = collect_logits(model, CropAdjusted(dataset, p), device,
                                        task=task, num_workers=workers)
        acc = float((logits.argmax(1) == labels).float().mean())
        rows.append({"padding": float(p), "accuracy": acc})
        print(f"  padding {p:+.2f} -> accuracy {acc:.4f}")
    return rows


def plot(rows, out_path, current=0.10, title=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib unavailable -- skipping plot)")
        return None

    xs = [r["padding"] for r in rows]
    ys = [r["accuracy"] for r in rows]
    best = max(rows, key=lambda r: r["accuracy"])

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(xs, ys, "o-", linewidth=2)
    ax.axvline(current, color="crimson", linestyle="--", linewidth=1.2,
               label=f"current get_face_roi padding = {current:g}")
    # Marked as an artifact, not a recommendation. The peak sits at 0 because 0 is the
    # only point where no resampling happens; the simulation cannot reveal image content
    # outside the crop, so it cannot locate a real optimum. A plain "best" line here
    # would be read as "use this padding" by anyone who saw the figure without the text.
    ax.axvline(best["padding"], color="seagreen", linestyle=":", linewidth=1.5,
               label=f"peak = {best['padding']:+g} ({best['accuracy']:.4f}) "
                     f"-- artifact of the simulation, not a recommendation")
    ax.set_xlabel("effective crop padding  (negative = tighter, positive = looser)")
    ax.set_ylabel("test accuracy")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    ax.set_title(title or "Crop-padding sensitivity (slope is the result; peak is not)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  curve -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Crop-padding sensitivity sweep")
    ap.add_argument("--model", default="emotion",
                    choices=["emotion", "fatigue", "pain"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--arch", choices=["custom", "resnet18"], default="custom")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--paddings", default="-0.2,-0.1,0.0,0.1,0.2,0.3",
                    help="Comma-separated padding factors to sweep")
    ap.add_argument("--current", type=float, default=0.10,
                    help="Padding currently hardcoded in face_detector.get_face_roi")
    ap.add_argument("--limit", type=int, default=None,
                    help="Cap test images (the sweep runs one pass per padding)")
    ap.add_argument("--tag", default=None,
                    help="Output tag (defaults to the model name)")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or args.model
    ckpt = args.checkpoint or os.path.join(CHECKPOINTS_DIR, f"{tag}_best.pth")
    if not os.path.exists(ckpt):
        raise SystemExit(f"No checkpoint at {ckpt}. Train the {args.model} model first.")

    _, _, test_ds, classes, clean = build_datasets(args.model, args.data_root,
                                                   augment=False)
    if args.limit:
        # Seeded random, not range(): ImageFolder sorts by class and the subject-disjoint
        # split hands out whole subjects, so a contiguous head is one subject with a
        # skewed class balance. Same trap as baselines.subsample_indices, which this is.
        from medisight.baselines import subsample_indices                     # noqa: E402
        test_ds = torch.utils.data.Subset(test_ds,
                                          subsample_indices(test_ds, args.limit))

    model = load_model(args.model, ckpt, device, args.arch)
    paddings = [float(p) for p in args.paddings.split(",")]

    print(f"Crop sensitivity sweep -- {args.model}, {len(test_ds)} test images")
    rows = sweep(model, test_ds, paddings, device, workers=args.workers)

    best = max(rows, key=lambda r: r["accuracy"])
    cur = min(rows, key=lambda r: abs(r["padding"] - args.current))
    delta = best["accuracy"] - cur["accuracy"]

    print(f"\nPeak: {best['padding']:+g} ({best['accuracy']:.4f})")
    print(f"Zero-change reference: {cur['accuracy']:.4f}")

    # The peak sits at 0 by construction: 0 means "test image untouched", and the
    # test images already carry the exact crop tightness the model trained on. So
    # the argmax says nothing about what padding get_face_roi should use - the
    # MediaPipe box is a different reference frame from the FER2013 crop. What the
    # sweep does measure is how fast accuracy decays on each side of a match, which
    # is what tells you which way to err at inference.
    losses = {r["padding"]: best["accuracy"] - r["accuracy"] for r in rows}
    tight = [p for p in losses if p < 0]
    loose = [p for p in losses if p > 0]
    print("\nSensitivity (accuracy lost per unit of crop mismatch):")
    if tight:
        print(f"  too tight: {max(losses[p] / abs(p) for p in tight):.3f} per 1.0 padding")
    if loose:
        print(f"  too loose: {max(losses[p] / abs(p) for p in loose):.3f} per 1.0 padding")
    print("=> This curve does NOT name the right get_face_roi padding. It only says "
          "which direction is cheaper to be wrong in; err that way.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot(rows, figure(f"{tag}_crop_sensitivity.png"),
         current=args.current,
         title=f"Crop-padding sensitivity -- {tag}")

    with open(os.path.join(RESULTS_DIR, f"{tag}_crop_sensitivity.json"), "w") as f:
        json.dump({"task": args.model, "tag": tag, "checkpoint": ckpt, "split_is_clean": clean,
                   "current_padding": args.current, "curve": rows,
                   "best": best, "delta_vs_current": delta}, f, indent=2)
    print(f"Results -> {RESULTS_DIR}/{tag}_crop_sensitivity.json")


if __name__ == "__main__":
    main()
