"""
Training entry point for MediSight-AI.

Every flag that changes what or how we train is exposed here so the ablation table in
docs/UPGRADE.md can be produced by `scripts/run_sweep.py` without editing code:

    --no_aug          turn augmentation off        (ablation A vs B)
    --class_weights   inverse-frequency loss       (ablation B vs C)
    --arch resnet18   pretrained backbone          (ablation C vs D)
    --subsample 0.3   train on a fraction          (keeps ablations to minutes)
    --multitask       shared-backbone MultiTaskNet (C1)

Each run appends per-epoch metrics to results/<tag>_history.csv, writes a curve PNG,
and drops results/<tag>.json with the final numbers plus the full config. Before this,
there was no record that training had ever happened.
"""

# Runnable either way: `python -m scripts.train` (documented) or
# `python scripts/train.py` (habit). The second puts scripts/ on sys.path instead of
# the repository root, so `medisight` would not import without this.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from medisight.dataset_loader import (class_weights, get_dataloaders,
                            get_multitask_dataloaders)
from medisight.models import DrowsinessNet, EmotionNet, MultiTaskNet, PainNet

from medisight.paths import CHECKPOINTS_DIR, RESULTS_DIR, figure  # noqa: E402
CKPT_DIR = CHECKPOINTS_DIR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args, num_classes):
    if args.multitask:
        return MultiTaskNet(pretrained=not args.no_pretrained)
    if args.arch == "resnet18":
        from torchvision import models as tvm
        m = tvm.resnet18(weights=None if args.no_pretrained else "DEFAULT")
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        if args.model in ("emotion", "pain"):
            # These tasks are 1-channel; adapt the stem rather than tripling the input.
            old = m.conv1
            m.conv1 = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                                stride=old.stride, padding=old.padding, bias=False)
            if not args.no_pretrained:
                # Sum the RGB filters -- standard trick, preserves the learned response.
                with torch.no_grad():
                    m.conv1.weight.copy_(old.weight.sum(dim=1, keepdim=True))
        return m
    if args.model == "emotion":
        return EmotionNet(num_classes=num_classes)
    if args.model == "fatigue":
        return DrowsinessNet(num_classes=num_classes,
                             pretrained=not args.no_pretrained)
    if args.model == "pain":
        return PainNet(num_classes=num_classes)
    raise ValueError(args.model)


class HistoryLogger:
    """Per-epoch metrics to CSV, plus a curve PNG at the end."""

    FIELDS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"]

    def __init__(self, tag):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        self.path = os.path.join(RESULTS_DIR, f"{tag}_history.csv")
        self.tag = tag
        self.rows = []
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.FIELDS)

    def log(self, **kw):
        row = [kw.get(k, "") for k in self.FIELDS]
        self.rows.append(kw)
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(row)

    def plot(self):
        if not self.rows:
            return None
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("  (matplotlib unavailable -- skipping curve plot)")
            return None

        ep = [r["epoch"] for r in self.rows]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(ep, [r["train_loss"] for r in self.rows], label="train")
        a1.plot(ep, [r["val_loss"] for r in self.rows], label="val")
        a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.legend(); a1.grid(alpha=.3)
        a2.plot(ep, [r["train_acc"] for r in self.rows], label="train")
        a2.plot(ep, [r["val_acc"] for r in self.rows], label="val")
        a2.set_xlabel("epoch"); a2.set_ylabel("accuracy"); a2.legend(); a2.grid(alpha=.3)
        fig.suptitle(self.tag)
        fig.tight_layout()
        out = figure(f"{self.tag}_curves.png")
        fig.savefig(out, dpi=120); plt.close(fig)
        print(f"  curves -> {out}")
        return out


def run_epoch(model, loader, criterion, optimizer, device, scaler, train, task=None):
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    use_amp = scaler is not None and device.type == "cuda"

    for inputs, labels in tqdm(loader, desc="train" if train else "val", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(inputs) if task is None else model(inputs, task=task)
                loss = criterion(outputs, labels)
            preds = outputs.argmax(1)

            if train:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        correct += (preds == labels).sum().item()
        n += labels.size(0)

    return total_loss / max(n, 1), correct / max(n, 1)


@torch.no_grad()
def evaluate_split(model, loader, device, task=None):
    model.eval()
    correct = n = 0
    for x, y in tqdm(loader, desc="test", leave=False):
        x, y = x.to(device), y.to(device)
        out = model(x) if task is None else model(x, task=task)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return correct / max(n, 1)


def train_single(args, device):
    train_loader, val_loader, test_loader, num_classes, meta = get_dataloaders(
        args.model,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        augment=not args.no_aug,
        subsample=args.subsample,
    )

    model = build_model(args, num_classes).to(device)

    weight = None
    if args.class_weights:
        weight = class_weights(meta["train_dataset"], num_classes).to(device)
        print("  class weights: " +
              ", ".join(f"{meta['classes'][i]}={weight[i]:.2f}"
                        for i in range(num_classes)))
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    tag = args.tag or args.model
    if args.dry_run:
        # A dry run's numbers are meaningless, so it must never overwrite the
        # checkpoint, history or results of a real run under the same tag.
        tag += "_dryrun"
    logger = HistoryLogger(tag)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    os.makedirs(CKPT_DIR, exist_ok=True)
    save_path = os.path.join(CKPT_DIR, f"{tag}_best.pth")
    epochs = 1 if args.dry_run else args.epochs
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer,
                                    device, scaler, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, optimizer,
                                    device, None, train=False)
        dt = time.time() - t0
        print(f"Epoch {epoch}/{epochs} | train {tr_loss:.4f}/{tr_acc:.4f} "
              f"| val {va_loss:.4f}/{va_acc:.4f} | {dt:.1f}s")
        logger.log(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                   val_loss=va_loss, val_acc=va_acc, seconds=round(dt, 2))

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), save_path)
            print(f"  new best -> {save_path}")

    logger.plot()

    if os.path.exists(save_path):
        # weights_only=True: torch.load unpickles, and unpickling a checkpoint executes
        # whatever the file tells it to. Everything saved here is a plain state_dict, so
        # restricting the loader costs nothing. See medisight_ai._load_model.
        model.load_state_dict(torch.load(save_path, map_location=device,
                                         weights_only=True))
    test_acc = evaluate_split(model, test_loader, device)
    print(f"Test accuracy: {test_acc:.4f}")

    return {
        "tag": tag,
        "task": args.model,
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "num_classes": num_classes,
        "classes": meta["classes"],
        "split_is_clean": meta["split_is_clean"],
        "train_class_counts": meta["train_class_counts"],
        "checkpoint": save_path,
    }


def train_multitask(args, device):
    train_rr, val_loaders, test_loaders, meta_all = get_multitask_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        augment=not args.no_aug,
        subsample=args.subsample,
    )

    model = MultiTaskNet(pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    tag = args.tag or "multitask"
    if args.dry_run:
        tag += "_dryrun"
    logger = HistoryLogger(tag)
    os.makedirs(CKPT_DIR, exist_ok=True)
    save_path = os.path.join(CKPT_DIR, f"{tag}_best.pth")
    epochs = 1 if args.dry_run else args.epochs
    best_mean = 0.0
    use_amp = device.type == "cuda"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, corr, loss_sum = 0, 0, 0.0
        for task, x, y in tqdm(train_rr, total=len(train_rr), desc="train", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x, task=task)
                loss = criterion(out, y)
            if use_amp:
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else:
                loss.backward(); optimizer.step()
            loss_sum += loss.item() * y.size(0)
            corr += (out.argmax(1) == y).sum().item()
            tot += y.size(0)

        val_accs = {t: evaluate_split(model, dl, device, task=t)
                    for t, dl in val_loaders.items()}
        mean_val = sum(val_accs.values()) / len(val_accs)
        dt = time.time() - t0
        print(f"Epoch {epoch}/{epochs} | train {loss_sum/max(tot,1):.4f}/"
              f"{corr/max(tot,1):.4f} | val " +
              " ".join(f"{t}={a:.4f}" for t, a in val_accs.items()) +
              f" | mean={mean_val:.4f} | {dt:.1f}s")
        logger.log(epoch=epoch, train_loss=loss_sum / max(tot, 1),
                   train_acc=corr / max(tot, 1), val_loss="",
                   val_acc=mean_val, seconds=round(dt, 2))

        if mean_val > best_mean:
            best_mean = mean_val
            torch.save(model.state_dict(), save_path)
            print(f"  new best -> {save_path}")

    logger.plot()
    if os.path.exists(save_path):
        # weights_only=True: torch.load unpickles, and unpickling a checkpoint executes
        # whatever the file tells it to. Everything saved here is a plain state_dict, so
        # restricting the loader costs nothing. See medisight_ai._load_model.
        model.load_state_dict(torch.load(save_path, map_location=device,
                                         weights_only=True))
    test_accs = {t: evaluate_split(model, dl, device, task=t)
                 for t, dl in test_loaders.items()}
    print("Test: " + " ".join(f"{t}={a:.4f}" for t, a in test_accs.items()))

    return {
        "tag": tag,
        "task": "multitask",
        "best_val_mean_acc": best_mean,
        "test_acc_per_task": test_accs,
        "params": sum(p.numel() for p in model.parameters()),
        "split_is_clean": {t: m["split_is_clean"] for t, m in meta_all.items()},
        "checkpoint": save_path,
    }


def main():
    p = argparse.ArgumentParser(description="Train MediSight-AI models")
    p.add_argument("--model", choices=["emotion", "fatigue", "pain"],
                   help="Task to train (omit when using --multitask)")
    p.add_argument("--multitask", action="store_true",
                   help="Train the shared-backbone MultiTaskNet on all three tasks")
    p.add_argument("--arch", choices=["custom", "resnet18"], default="custom",
                   help="Backbone for single-task runs")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data_root", default="data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default=None,
                   help="Name for checkpoint/results files (defaults to the task name)")
    p.add_argument("--no_aug", action="store_true", help="Disable augmentation")
    p.add_argument("--class_weights", action="store_true",
                   help="Inverse-frequency class weighting in the loss")
    p.add_argument("--no_pretrained", action="store_true",
                   help="Train the backbone from scratch")
    p.add_argument("--subsample", type=float, default=1.0,
                   help="Fraction of the TRAIN split to use (val/test stay full)")
    p.add_argument("--dry_run", action="store_true",
                   help="One epoch on 2%% of the data -- validates the pipeline, "
                        "produces no usable model")
    args = p.parse_args()

    if not args.multitask and not args.model:
        p.error("--model is required unless --multitask is given")

    if args.dry_run and args.subsample == 1.0:
        # A dry run exists to prove the pipeline works, not to train anything.
        args.subsample = 0.02

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if args.dry_run:
        print("DRY RUN: 1 epoch, 2% of train data. Numbers from this run are meaningless.")

    result = train_multitask(args, device) if args.multitask else train_single(args, device)

    result["config"] = vars(args)
    result["device"] = str(device)
    if args.subsample < 1.0:
        result["subsample_fraction"] = args.subsample

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{result['tag']}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results -> {out}")

    clean = result.get("split_is_clean")
    if clean is False or (isinstance(clean, dict) and not all(clean.values())):
        print("\n*** These numbers come from a RANDOM split, not a subject-disjoint one.")
        print("*** Fix subject_of() in medisight/dataset_loader.py before reporting them.\n")


if __name__ == "__main__":
    main()
