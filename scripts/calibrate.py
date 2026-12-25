"""
Confidence calibration by temperature scaling.

The demo prints "Drowsy 99.7%". That number is a softmax output, and a softmax output
is not a probability -- modern neural networks are systematically overconfident, and
the gap widens with model capacity (Guo et al., 2017, "On Calibration of Modern Neural
Networks"). A model that says 99% and is right 80% of the time is lying to the user in
a way that matters more than a couple of points of accuracy, because the interface
invites the user to act on the number.

Temperature scaling is the cheapest fix that works: learn a single scalar T on the
VALIDATION set and divide the logits by it.

    p = softmax(z / T)

One parameter, fitted post-hoc, monotonic in the logits -- so it cannot change any
argmax and therefore cannot change accuracy by even one sample. It only makes the
confidences honest. That property is asserted in tests/test_medisight.py.

Fitted on validation, never on test. Fitting T on the test set would produce a lovely
ECE and mean nothing.
"""

# Runnable either way: `python -m scripts.calibrate` (documented) or
# `python scripts/calibrate.py` (habit). The second puts scripts/ on sys.path instead of
# the repository root, so `medisight` would not import without this.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from medisight.dataset_loader import build_datasets, get_transforms
from medisight.evaluate import collect_logits, load_model

from medisight.paths import CHECKPOINTS_DIR, RESULTS_DIR, figure  # noqa: E402


def expected_calibration_error(probs, labels, n_bins=15):
    """
    ECE with equal-width confidence bins.

    Weighted mean over bins of |accuracy - mean confidence|. 0 is perfect.
    Returns (ece, per_bin_stats) where the stats drive the reliability diagram.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    stats = []
    n = len(labels)

    for lo, hi in zip(edges[:-1], edges[1:]):
        # Lower-exclusive / upper-inclusive, with the first bin including 0.
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        count = int(m.sum())
        if count == 0:
            stats.append({"lo": float(lo), "hi": float(hi), "count": 0,
                          "accuracy": None, "confidence": None})
            continue
        acc = float(correct[m].mean())
        avg_conf = float(conf[m].mean())
        ece += (count / n) * abs(acc - avg_conf)
        stats.append({"lo": float(lo), "hi": float(hi), "count": count,
                      "accuracy": acc, "confidence": avg_conf})

    return float(ece), stats


def fit_temperature(logits, labels, max_iter=100, lr=0.01):
    """
    Fit T by minimising NLL on the given (validation) logits with LBFGS.

    Optimises log_T rather than T directly so T stays strictly positive without
    needing a constrained optimiser -- a negative or zero temperature would flip or
    blow up the distribution.
    """
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)

    log_t = torch.zeros(1, requires_grad=True)     # T = exp(0) = 1
    opt = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def apply_temperature(logits, T):
    return torch.as_tensor(logits, dtype=torch.float32) / T


def reliability_diagram(stats_before, stats_after, ece_before, ece_after,
                        out_path, title=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib unavailable -- skipping reliability diagram)")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, stats, ece, name in ((axes[0], stats_before, ece_before, "before"),
                                 (axes[1], stats_after, ece_after, "after (T-scaled)")):
        centres = [(s["lo"] + s["hi"]) / 2 for s in stats]
        accs = [s["accuracy"] if s["accuracy"] is not None else 0 for s in stats]
        ax.bar(centres, accs, width=1.0 / len(stats) * 0.9,
               edgecolor="black", linewidth=0.5, label="accuracy")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
        ax.set_xlabel("confidence")
        ax.set_title(f"{name}  (ECE = {ece:.4f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("accuracy")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  reliability diagram -> {out_path}")
    return out_path


def calibrate_model(model, val_ds, test_ds, device, task=None, n_bins=15,
                    workers=0):
    """Fit T on val, report ECE on test before and after. Returns a dict."""
    val_logits, val_labels = collect_logits(model, val_ds, device, task=task,
                                            num_workers=workers)
    test_logits, test_labels = collect_logits(model, test_ds, device, task=task,
                                              num_workers=workers)

    T = fit_temperature(val_logits, val_labels)

    p_before = F.softmax(test_logits, dim=1).numpy()
    p_after = F.softmax(apply_temperature(test_logits, T), dim=1).numpy()
    y = test_labels.numpy()

    ece_b, stats_b = expected_calibration_error(p_before, y, n_bins)
    ece_a, stats_a = expected_calibration_error(p_after, y, n_bins)

    acc_b = float((p_before.argmax(1) == y).mean())
    acc_a = float((p_after.argmax(1) == y).mean())

    return {
        "temperature": T,
        "ece_before": ece_b,
        "ece_after": ece_a,
        "ece_reduction": ece_b - ece_a,
        "accuracy_before": acc_b,
        "accuracy_after": acc_a,
        "mean_confidence_before": float(p_before.max(1).mean()),
        "mean_confidence_after": float(p_after.max(1).mean()),
        "n_bins": n_bins,
        "bins_before": stats_b,
        "bins_after": stats_a,
    }


def main():
    ap = argparse.ArgumentParser(description="Temperature-scale a MediSight-AI model")
    ap.add_argument("--model", required=True, choices=["emotion", "fatigue", "pain"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--arch", choices=["custom", "resnet18"], default="custom")
    ap.add_argument("--multitask", action="store_true")
    ap.add_argument("--tag", default=None,
                    help="Output tag (defaults to model name or multitask_<model>)")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or (f"multitask_{args.model}" if args.multitask else args.model)
    if args.checkpoint:
        ckpt = args.checkpoint
    elif args.multitask:
        ckpt = os.path.join(CHECKPOINTS_DIR, "multitask_best.pth")
    else:
        ckpt = os.path.join(CHECKPOINTS_DIR, f"{tag}_best.pth")

    size = 224 if args.multitask else None
    _, val_ds, test_ds, classes, clean = build_datasets(
        args.model, args.data_root, augment=False, size=size)
    if args.multitask:
        tf = get_transforms("multitask", False, False, 224)
        val_ds.transform = test_ds.transform = tf

    model = load_model(args.model, ckpt, device, args.arch, args.multitask)
    head = args.model if args.multitask else None

    out = calibrate_model(model, val_ds, test_ds, device, task=head,
                          n_bins=args.bins, workers=args.workers)

    print(f"\nFitted temperature T = {out['temperature']:.4f}")
    print(f"  ECE  before {out['ece_before']:.4f}  ->  after {out['ece_after']:.4f}"
          f"   ({out['ece_reduction']:+.4f})")
    print(f"  mean confidence  {out['mean_confidence_before']:.4f}"
          f"  ->  {out['mean_confidence_after']:.4f}")
    print(f"  accuracy  {out['accuracy_before']:.4f}  ->  {out['accuracy_after']:.4f}"
          "   (temperature scaling is argmax-preserving; these must match)")
    if out["ece_after"] > out["ece_before"]:
        print("  NOTE: ECE got worse. That usually means the validation and test "
              "distributions differ, or the val split is too small to fit T on.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    reliability_diagram(out["bins_before"], out["bins_after"],
                        out["ece_before"], out["ece_after"],
                        figure(f"{tag}_reliability.png"),
                        title=f"{tag} calibration")

    out.update({"tag": tag, "task": args.model, "classes": classes,
                "checkpoint": ckpt, "split_is_clean": clean})
    path = os.path.join(RESULTS_DIR, f"{tag}_calibration.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Calibration -> {path}")


if __name__ == "__main__":
    main()
