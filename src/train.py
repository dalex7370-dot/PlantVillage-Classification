"""Train a model and keep the checkpoint with the best validation macro-F1.

Run from the repository root:
    python src/train.py --model resnet18
    python src/train.py --model simple_cnn

Outputs:
    checkpoints/<model>/best.pt           - best weights (not committed; large)
    results/<model>/history.json          - per-epoch train/val loss, accuracy, macro-F1
    results/<model>/learning_curves.png
    results/<model>/training_summary.json - device, time, parameters, best epoch
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from dataset import make_loader
from model import MODEL_NAMES, build_model, count_parameters
from utils import ensure_dir, get_device, load_config, save_json, set_seed


def class_weights(train_labels, num_classes):
    """Inverse-frequency weights, scaled so the average weight is 1."""
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    training = optimizer is not None
    model.train(training)
    total_loss, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels, _ in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            preds.append(outputs.argmax(1).cpu())
            targets.append(labels.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {
        "loss": total_loss / len(targets),
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro"),
    }

def plot_learning_curves(history, title, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, label in zip(axes, ["loss", "accuracy", "macro_f1"], ["Loss", "Accuracy", "Macro-F1"]):
        ax.plot(epochs, history[f"train_{key}"], marker="o", label="Train")
        ax.plot(epochs, history[f"val_{key}"], marker="o", label="Validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Learning curves: {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (for quick tests)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    mcfg = cfg["models"][args.model]
    epochs = args.epochs or mcfg["epochs"]
    classes = cfg["data"]["classes"]

    train_loader = make_loader(cfg, "train", train=True)
    val_loader = make_loader(cfg, "val", train=False)
    print(f"Device: {device} | train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)}")

    model = build_model(args.model, len(classes), cfg).to(device)
    n_params = count_parameters(model)
    print(f"Model: {args.model} ({n_params:,} trainable parameters)")

    weight = None
    if cfg["training"]["class_weighted_loss"]:
        weight = class_weights(train_loader.dataset.df["label_idx"].to_numpy(), len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg["training"]["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)