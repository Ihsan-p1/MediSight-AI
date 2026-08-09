"""
Evaluation for MediSight-AI: per-class metrics, confusion matrix, error grids,
robustness sweep.

Overall accuracy on an imbalanced dataset is close to useless -- a model that never
predicts "disgust" (500 of 28709 FER2013 training images) loses under 2% accuracy for
completely failing at one of its seven classes. Per-class recall is where that shows up,
which is why every table here is broken out by class.

The error grid is the part worth actually looking at: eight faces the model got wrong
with the highest confidence tells you more about what it has learned than another
decimal place of accuracy does.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from medisight.dataset_loader import build_datasets, get_transforms
from medisight.models import DrowsinessNet, EmotionNet, MultiTaskNet, PainNet

from medisight.paths import CHECKPOINTS_DIR, RESULTS_DIR, figure  # noqa: E402

MODEL_FOR = {"emotion": (EmotionNet, 7), "fatigue": (DrowsinessNet, 2),
             "pain": (PainNet, 3)}


def load_model(task, checkpoint, device, arch="custom", multitask=False):
    if multitask:
        model = MultiTaskNet(pretrained=False)
    elif arch == "resnet18":
        from torchvision import models as tvm
        import torch.nn as nn
        model = tvm.resnet18(weights=None)
        n = MODEL_FOR[task][1]
        model.fc = nn.Linear(model.fc.in_features, n)
        if task in ("emotion", "pain"):
            old = model.conv1
            model.conv1 = nn.Conv2d(1, old.out_channels, old.kernel_size,
                                    old.stride, old.padding, bias=False)
    else:
        cls, n = MODEL_FOR[task]
        model = cls(num_classes=n) if task != "fatigue" else cls(num_classes=n,
                                                                 pretrained=False)
    # weights_only=True -- see medisight_ai._load_model for why this is not optional.
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def collect_logits(model, dataset, device, batch_size=64, task=None, num_workers=0):
    """Returns (logits [N,C], labels [N]) over a dataset, in dataset order."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                         shuffle=False, num_workers=num_workers)
    all_logits, all_labels = [], []
    for x, y in tqdm(loader, desc="collect", leave=False):
        out = model(x.to(device)) if task is None else model(x.to(device), task=task)
        all_logits.append(out.float().cpu())
        all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


# =============================================================
# Metrics
# =============================================================

def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        cm[int(t), int(p)] += 1
    return cm


def per_class_metrics(cm, classes):
    """Precision / recall / F1 / support per class, plus macro and weighted means."""
    rows = {}
    for i, name in enumerate(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows[name] = {"precision": float(prec), "recall": float(rec),
                      "f1": float(f1), "support": int(cm[i, :].sum())}
    support = np.array([rows[c]["support"] for c in classes], dtype=float)
    macro = {k: float(np.mean([rows[c][k] for c in classes]))
             for k in ("precision", "recall", "f1")}
    weighted = {k: float(np.average([rows[c][k] for c in classes],
                                    weights=support if support.sum() else None))
                for k in ("precision", "recall", "f1")}
    accuracy = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    return {"per_class": rows, "macro": macro, "weighted": weighted,
            "accuracy": accuracy}


def format_report(metrics, classes, cm, title=""):
    w = max(len(c) for c in classes) + 2
    lines = []
    if title:
        lines += [title, "=" * len(title)]
    lines.append(f"{'class':<{w}}{'prec':>8}{'recall':>8}{'f1':>8}{'support':>9}")
    for c in classes:
        r = metrics["per_class"][c]
        lines.append(f"{c:<{w}}{r['precision']:>8.3f}{r['recall']:>8.3f}"
                     f"{r['f1']:>8.3f}{r['support']:>9d}")
    m, wt = metrics["macro"], metrics["weighted"]
    lines.append("-" * (w + 33))
    lines.append(f"{'macro avg':<{w}}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}")
    lines.append(f"{'weighted avg':<{w}}{wt['precision']:>8.3f}{wt['recall']:>8.3f}{wt['f1']:>8.3f}")
    lines.append(f"{'accuracy':<{w}}{metrics['accuracy']:>8.3f}")
    lines.append("")
    lines.append("confusion matrix (rows = true, cols = predicted)")
    header = " " * w + "".join(f"{c[:6]:>8}" for c in classes)
    lines.append(header)
    for i, c in enumerate(classes):
        lines.append(f"{c:<{w}}" + "".join(f"{int(v):>8}" for v in cm[i]))
    return "\n".join(lines)


# =============================================================
# Error grid
# =============================================================

def save_error_grid(dataset, logits, labels, classes, out_path, k=8):
    """
    Grid of the k most-confidently-wrong test images.

    These are the failures worth reading: the model was sure and it was wrong.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib unavailable -- skipping error grid)")
        return None

    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(1)
    wrong = (pred != labels).nonzero(as_tuple=True)[0]
    if len(wrong) == 0:
        print("  no misclassifications -- no error grid produced")
        return None

    order = wrong[conf[wrong].argsort(descending=True)][:k]
    cols = min(4, len(order))
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, order):
        img, _ = dataset[int(idx)]
        arr = img.detach().cpu().numpy()
        # Undo normalization for display.
        if arr.shape[0] == 1:
            arr = arr[0] * 0.5 + 0.5
            ax.imshow(np.clip(arr, 0, 1), cmap="gray")
        else:
            mean = np.array([0.485, 0.456, 0.406])[:, None, None]
            std = np.array([0.229, 0.224, 0.225])[:, None, None]
            arr = np.transpose(arr * std + mean, (1, 2, 0))
            ax.imshow(np.clip(arr, 0, 1))
        ax.set_title(f"true: {classes[int(labels[idx])]}\n"
                     f"pred: {classes[int(pred[idx])]} ({conf[idx]:.2f})",
                     fontsize=9)
    fig.suptitle("Most-confidently-wrong predictions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  error grid -> {out_path}")
    return out_path


# =============================================================
# Robustness
# =============================================================

class Perturbation:
    """
    Controlled corruptions applied to the normalized tensor.

    This is a stand-in for deployment-condition variation (bad lighting, a tilted
    laptop, a cheap webcam). It is explicitly NOT a fairness measurement -- FER2013 and
    CK+ carry no demographic labels, so per-group accuracy cannot be computed, and
    inferring group membership from the images to fake it would be worse than saying so.
    See docs/UPGRADE.md section 5.
    """

    def __init__(self, name, fn):
        self.name = name
        self.fn = fn

    def __call__(self, x):
        return self.fn(x)


def _norm_stats(task):
    """(mean, std) the task's transform normalised with, as broadcastable tensors."""
    from medisight.dataset_loader import IMAGENET_MEAN, IMAGENET_STD
    if task in ("fatigue", "multitask"):
        m, s = IMAGENET_MEAN, IMAGENET_STD
    else:
        m, s = [0.5], [0.5]
    return (torch.tensor(m).view(-1, 1, 1), torch.tensor(s).view(-1, 1, 1))


def _brightness(f, mean, std):
    """
    Multiply pixel intensity by `f`, expressed in normalised space.

    The previous version was `x + (f - 1) * 2.0` -- an additive shift in NORMALISED
    space, which is not a fixed brightness change because each task normalises with a
    different std. At f=0.7 it dimmed emotion and pain by 0.30 of the pixel range
    (std 0.5) but fatigue by only 0.135 (std ~0.225), so the robustness table compared
    perturbations 2.2x apart in strength and labelled them both "x0.7".

    Denormalise, scale, renormalise:  x*std + mean -> f*(x*std + mean) -> back.
    Algebraically x*f + mean*(f-1)/std, which is one multiply and one add per element.
    """
    shift = mean * (f - 1.0) / std
    return lambda x: x * f + shift


def _contrast(f):
    return lambda x: (x - x.mean()) * f + x.mean()


def _rotate(deg):
    from torchvision.transforms.functional import rotate
    return lambda x: rotate(x.unsqueeze(0), deg).squeeze(0)


def _blur(sigma):
    from torchvision.transforms.functional import gaussian_blur
    k = max(3, int(2 * round(3 * sigma) + 1))
    return lambda x: gaussian_blur(x.unsqueeze(0), [k, k], [sigma, sigma]).squeeze(0)


def default_perturbations(task=None):
    # Brightness needs the task's normalisation constants to mean the same thing across
    # tasks; the others are already scale-free in normalised space.
    mean, std = _norm_stats(task)
    return [
        Perturbation("brightness x0.7", _brightness(0.7, mean, std)),
        Perturbation("brightness x1.3", _brightness(1.3, mean, std)),
        Perturbation("contrast x0.7", _contrast(0.7)),
        Perturbation("contrast x1.3", _contrast(1.3)),
        Perturbation("rotation -15deg", _rotate(-15)),
        Perturbation("rotation +15deg", _rotate(15)),
        Perturbation("blur sigma=1.5", _blur(1.5)),
    ]


class PerturbedDataset(torch.utils.data.Dataset):
    def __init__(self, base, perturbation):
        self.base, self.p = base, perturbation

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return self.p(x), y


@torch.no_grad()
def robustness_sweep(model, dataset, device, task=None, limit=None, norm_task=None):
    """
    Accuracy under each perturbation, as a delta from clean accuracy.

    `task` selects the head on a multitask model. `norm_task` says which normalisation
    the dataset's transform used, and they are not the same thing: a multitask model
    evaluated on its emotion head still reads ImageNet-normalised 224x224 input. Only
    the brightness perturbation depends on it.
    """
    if limit and limit < len(dataset):
        # Must be a random subset, not range(limit): ImageFolder sorts samples by
        # class, so a contiguous head is nearly single-class and every delta below
        # would be measured against a skewed clean accuracy. Fixed seed keeps the
        # sweep reproducible across runs.
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(dataset), generator=g)[:limit].tolist()
        dataset = torch.utils.data.Subset(dataset, idx)

    logits, labels = collect_logits(model, dataset, device, task=task)
    clean = float((logits.argmax(1) == labels).float().mean())

    out = {"clean": clean, "perturbed": {}}
    for p in default_perturbations(norm_task):
        pl, plabels = collect_logits(model, PerturbedDataset(dataset, p), device, task=task)
        acc = float((pl.argmax(1) == plabels).float().mean())
        out["perturbed"][p.name] = {"acc": acc, "delta": acc - clean}
        print(f"  {p.name:<20} acc {acc:.4f}  ({acc - clean:+.4f})")
    return out


# =============================================================
# CLI
# =============================================================

def main():
    ap = argparse.ArgumentParser(description="Evaluate a MediSight-AI checkpoint")
    ap.add_argument("--model", required=True, choices=["emotion", "fatigue", "pain"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--arch", choices=["custom", "resnet18"], default="custom")
    ap.add_argument("--multitask", action="store_true",
                    help="Checkpoint is a MultiTaskNet; --model selects the head")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--robustness_limit", type=int, default=2000,
                    help="Cap images used for the robustness sweep (it runs 7 passes)")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.tag or (f"multitask_{args.model}" if args.multitask else args.model)

    # --tag must select the checkpoint too, not just name the output. It used to name
    # only the output, so `--tag emotion_cw` scored emotion_best.pth and wrote the result
    # to emotion_cw_eval.json -- a file that looks like a measurement of a run that was
    # never evaluated. --multitask keeps priority because its tag is per-head while its
    # checkpoint is not.
    if args.checkpoint:
        ckpt = args.checkpoint
    elif args.multitask:
        ckpt = os.path.join(CHECKPOINTS_DIR, "multitask_best.pth")
    else:
        ckpt = os.path.join(CHECKPOINTS_DIR, f"{tag}_best.pth")
    if not os.path.exists(ckpt):
        raise SystemExit(f"No checkpoint at {ckpt}. Train it first, or pass --checkpoint.")

    size = 224 if args.multitask else None
    train_ds, val_ds, test_ds, classes, clean_split = build_datasets(
        args.model, args.data_root, augment=False, size=size)
    if args.multitask:
        tf = get_transforms("multitask", False, False, 224)
        for d in (val_ds, test_ds):
            d.transform = tf
    dataset = val_ds if args.split == "val" else test_ds

    model = load_model(args.model, ckpt, device, args.arch, args.multitask)
    head = args.model if args.multitask else None

    logits, labels = collect_logits(model, dataset, device, task=head,
                                    num_workers=args.workers)
    preds = logits.argmax(1)
    cm = confusion_matrix(labels.numpy(), preds.numpy(), len(classes))
    metrics = per_class_metrics(cm, classes)

    print()
    print(format_report(metrics, classes, cm,
                        title=f"{tag} -- {args.split} split ({len(dataset)} images)"))
    print()

    if not clean_split:
        print("*** RANDOM split (subject parsing failed) -- these numbers are LEAKED ***\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    save_error_grid(dataset, logits, labels, classes,
                    figure(f"{tag}_errors.png"))

    payload = {"tag": tag, "task": args.model, "split": args.split,
               "checkpoint": ckpt, "classes": classes,
               "split_is_clean": clean_split,
               "confusion_matrix": cm.tolist(), **metrics}

    if args.robustness:
        print("Robustness sweep:")
        payload["robustness"] = robustness_sweep(
            model, dataset, device, task=head, limit=args.robustness_limit,
            norm_task="multitask" if args.multitask else args.model)

    out = os.path.join(RESULTS_DIR, f"{tag}_eval.json")
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nMetrics -> {out}")


if __name__ == "__main__":
    main()
